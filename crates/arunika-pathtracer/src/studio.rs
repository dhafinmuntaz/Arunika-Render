//! Studio Progressive Path Tracer (Phase 3 - Dual Engine Option C).
//!
//! Physical Monte Carlo path tracing engine with:
//! - Cache-friendly sorted BVH + fixed-stack traversal (0 heap allocations per ray)
//! - Global Illumination (light bouncing between walls/floor/ceiling)
//! - Full PBR materials: Albedo + sRGB texture + PNG alpha cutout,
//!   Roughness, Metallic, Dielectric Fresnel Specular, Clearcoat, Glass
//!   Transmission (IOR + Schlick), Textured Emissive, Unlit, and CullMode
//! - Physical artificial lights (Point, Spot, Rect/Strip Area Light, Disc) + Sun
//! - Explicit Emissive Triangle NEE (neon/TV-lit interior rooms converge fast)
//! - Progressive chunked rendering (4 SPP/update) + cancel & finish-early

pub use arunika_core::sky::SkyParams as PtSkyParams;
use arunika_core::CullMode;
use glam::{Vec2, Vec3};
use image::RgbaImage;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[inline]
fn srgb_to_linear(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// One triangle in Bevy world coordinates (Y-up, meters), complete with
/// smooth per-vertex normals, UVs, and optional vertex colors already baked.
#[derive(Clone, Debug)]
pub struct PtTriangle {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub n0: Vec3,
    pub n1: Vec3,
    pub n2: Vec3,
    pub uv0: Vec2,
    pub uv1: Vec2,
    pub uv2: Vec2,
    pub c0: Vec3,
    pub c1: Vec3,
    pub c2: Vec3,
    pub material: usize,
}

/// PBR material synced directly from the viewer Inspector.
#[derive(Clone, Debug)]
pub struct PtMaterial {
    pub albedo: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub specular: f32,
    pub specular_tint: Vec3,
    pub clearcoat: f32,
    pub opacity: f32,
    pub transmission: f32,
    pub ior: f32,
    pub alpha_mask: f32,
    pub base_has_alpha: bool,
    pub base_tex: Option<usize>,
    pub normal_tex: Option<usize>,
    pub normal_scale: f32,
    pub normal_flip_y: bool,
    pub metal_rough_tex: Option<usize>,
    pub ao_tex: Option<usize>,
    pub ao_strength: f32,
    pub uv_mat: [f32; 4],
    pub uv_offset: [f32; 2],
    pub is_ground: bool,
    pub emissive: bool,
    pub emissive_color: Vec3,
    pub emissive_intensity: f32,
    pub emissive_fixture_visible: bool,
    pub unlit: bool,
    pub cull: CullMode,
    /// Rounded-edge bevel shading radius in millimeters (`0.0` = off).
    pub edge_bevel_mm: f32,
    /// Single-plane architectural glass (Fresnel reflection + straight tinted pass-through without TIR/bending).
    pub thin_walled: bool,
}

impl Default for PtMaterial {
    fn default() -> Self {
        Self {
            albedo: Vec3::splat(0.8),
            roughness: 0.9,
            metallic: 0.0,
            specular: 0.5,
            specular_tint: Vec3::ONE,
            clearcoat: 0.0,
            opacity: 1.0,
            transmission: 0.0,
            ior: 1.5,
            alpha_mask: 0.0,
            base_has_alpha: false,
            base_tex: None,
            normal_tex: None,
            normal_scale: 1.0,
            normal_flip_y: false,
            metal_rough_tex: None,
            ao_tex: None,
            ao_strength: 1.0,
            uv_mat: [1.0, 0.0, 0.0, 1.0],
            uv_offset: [0.0, 0.0],
            is_ground: false,
            emissive: false,
            emissive_color: Vec3::ONE,
            emissive_intensity: 0.0,
            emissive_fixture_visible: true,
            unlit: false,
            cull: CullMode::Both,
            edge_bevel_mm: 0.0,
            thin_walled: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtLightKind {
    Point,
    Spot,
    Rect,
    Strip,
    Disc,
}

/// Physical artificial light (Bevy Y-up coordinates, meters).
#[derive(Clone, Debug)]
pub struct PtLight {
    pub kind: PtLightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// Linear RGB color.
    pub color: Vec3,
    /// Power in exposed path tracer units.
    pub power: f32,
    pub range: f32,
    pub width: f32,
    pub height: f32,
    pub radius: f32,
    pub inner_cos: f32,
    pub outer_cos: f32,
    pub cast_shadow: bool,
    pub light_only: bool,
    /// Optional normalized LM-63 IES angular intensity LUT (`0..=180 deg`, 2 deg steps).
    pub ies_lut: Option<[f32; 91]>,
}

#[derive(Clone, Debug)]
pub enum PtSkyMode {
    GeoSky(PtSkyParams),
    SolidColor(Vec3),
    Hdri {
        width: u32,
        height: u32,
        /// Linear RGB equirectangular.
        data: Vec<[f32; 3]>,
    },
}

/// Environment & exposure parameters for the Studio Path Tracer.
#[derive(Clone, Debug)]
pub struct PtEnvironment {
    pub sky: PtSkyMode,
    pub env_intensity: f32,
    /// Photometric EV14 sky scale matching Bevy `SKY_IBL_CD_M2 * base_ev_scale`.
    pub sky_scale: f32,
    pub exposure_gain: f32,
    pub transparent_bg: bool,
    pub fog_enabled: bool,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub fog_base_height: f32,
    pub fog_mie_g: f32,
    /// Linear fog horizon color (in base EV14 units, scaled with `sky_scale`).
    pub fog_color: Vec3,
    pub sun_dir: Option<Vec3>,
    pub sun_color: Vec3,
    pub sun_strength: f32,
    /// Apparent angular radius of the solar disc (radians): ~0.008 rad clear sun -> up to ~0.12 rad overcast.
    pub sun_angular_radius: f32,
    /// Optional 3D section cut plane `[nx, ny, nz, d]` where `dot(n, p) + d > 0` is clipped away.
    pub section_plane: Option<[f32; 4]>,
}

/// Perspective/orthographic camera matching the Bevy camera 1:1 (including Thin-Lens DOF & 2-Point shift).
#[derive(Clone, Copy, Debug)]
pub struct PtCamera {
    pub origin: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// Vertical FOV in radians (for perspective).
    pub vfov_rad: f32,
    /// Reference width/height aspect (window aspect when sub_rect is active).
    pub aspect: f32,
    /// If `Some(h)`, an orthographic camera with a view height of `h` meters.
    pub ortho_height: Option<f32>,
    /// Safe Frame sub-rect `[u0, v_bottom, du, dv]` in 0..1 (bottom-left origin).
    pub sub_rect: Option<[f32; 4]>,
    /// Thin-lens aperture radius in meters (`0.0` = pinhole).
    pub aperture_radius: f32,
    /// Focal distance in meters (`focal_distance > 0.0`).
    pub focal_distance: f32,
    /// Vertical lens shift (fractional NDC offset for 2-Point perspective).
    pub vertical_shift: f32,
}

impl PtCamera {
    #[inline]
    pub fn ray(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        self.ray_sample(u, v, 0.5, 0.5)
    }

    #[inline]
    pub fn ray_sample(&self, u: f32, v: f32, lens_u: f32, lens_v: f32) -> (Vec3, Vec3) {
        let (u_eff, v_eff) = if let Some([u0, v_bot, du, dv]) = self.sub_rect {
            (u0 + u * du, v_bot + v * dv)
        } else {
            (u, v)
        };
        let sx = 2.0 * u_eff - 1.0;
        let sy = 2.0 * v_eff - 1.0 + 2.0 * self.vertical_shift;
        if let Some(oh) = self.ortho_height {
            let hh = oh * 0.5;
            let hw = hh * self.aspect;
            let orig = self.origin + sx * hw * self.right + sy * hh * self.up;
            (orig, self.forward)
        } else {
            let hh = (self.vfov_rad * 0.5).tan();
            let hw = hh * self.aspect;
            let pinhole_dir = (self.forward + sx * hw * self.right + sy * hh * self.up).normalize();
            if self.aperture_radius > 1e-6 && self.focal_distance > 1e-3 {
                // Shirley concentric disk mapping on thin lens
                let (a, b) = (2.0 * lens_u - 1.0, 2.0 * lens_v - 1.0);
                let (r, phi) = if a == 0.0 && b == 0.0 {
                    (0.0, 0.0)
                } else if a.abs() > b.abs() {
                    (a, std::f32::consts::FRAC_PI_4 * (b / a))
                } else {
                    (
                        b,
                        std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_4 * (a / b),
                    )
                };
                let dx = self.aperture_radius * r * phi.cos();
                let dy = self.aperture_radius * r * phi.sin();
                let cos_z = pinhole_dir.dot(self.forward).max(1e-3);
                let focus_pt = self.origin + pinhole_dir * (self.focal_distance / cos_z);
                let new_orig = self.origin + self.right * dx + self.up * dy;
                let new_dir = (focus_pt - new_orig).normalize();
                (new_orig, new_dir)
            } else {
                (self.origin, pinhole_dir)
            }
        }
    }
}

/// Complete scene snapshot ready to render on a background thread (Send + Sync).
pub struct PtScene {
    pub triangles: Vec<PtTriangle>,
    pub materials: Vec<PtMaterial>,
    pub textures: Vec<Arc<RgbaImage>>,
    pub lights: Vec<PtLight>,
    pub env: PtEnvironment,
    /// Optional caller-supplied scene content fingerprint (`0` = hash triangles directly).
    pub cache_key: u64,
}

/// Studio Path Tracer render settings.
#[derive(Clone, Copy, Debug)]
pub struct StudioRenderConfig {
    pub width: u32,
    pub height: u32,
    pub target_spp: u32,
    pub max_depth: u32,
    pub chunk_spp: u32,
    /// Stop sampling converged pixels early using online Welford luminance variance.
    pub adaptive_sampling: bool,
    /// Minimum samples per pixel before adaptive convergence checks begin.
    pub adaptive_min_spp: u32,
    /// Relative standard error threshold for stopping converged pixels.
    pub adaptive_noise_threshold: f32,
}

impl Default for StudioRenderConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            target_spp: 64,
            max_depth: 6,
            chunk_spp: 4,
            adaptive_sampling: true,
            adaptive_min_spp: 8,
            adaptive_noise_threshold: 0.025,
        }
    }
}

/// Linear HDR output + optional AOV from the Studio Path Tracer.
#[derive(Clone, Debug)]
pub struct StudioOutput {
    pub width: u32,
    pub height: u32,
    pub spp_done: u32,
    pub total_samples_traced: u64,
    pub converged_pixels: u32,
    pub rgba_linear: Vec<[f32; 4]>,
    pub albedo: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub backend_used: &'static str,
}

// ---------------------------------------------------------------------------
// Fast cache-friendly BVH (precomputed edges + fixed stack traversal)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct FastTri {
    pub(crate) v0: Vec3,
    pub(crate) e1: Vec3,
    pub(crate) e2: Vec3,
    pub(crate) n0: Vec3,
    pub(crate) n1: Vec3,
    pub(crate) n2: Vec3,
    pub(crate) geo_n: Vec3,
    pub(crate) tan: Vec3,
    pub(crate) bitan: Vec3,
    pub(crate) uv0: Vec2,
    pub(crate) uv1: Vec2,
    pub(crate) uv2: Vec2,
    pub(crate) c0: Vec3,
    pub(crate) c1: Vec3,
    pub(crate) c2: Vec3,
    pub(crate) material: usize,
    pub(crate) area: f32,
}

impl FastTri {
    fn from_pt(t: &PtTriangle) -> Self {
        let e1 = t.v1 - t.v0;
        let e2 = t.v2 - t.v0;
        let c = e1.cross(e2);
        let len = c.length();
        let geo_n = if len > 1e-10 { c / len } else { Vec3::Y };
        let du1 = t.uv1 - t.uv0;
        let du2 = t.uv2 - t.uv0;
        let det = du1.x * du2.y - du2.x * du1.y;
        let (tan, bitan) = if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            let tx = ((e1 * du2.y - e2 * du1.y) * inv).normalize_or_zero();
            let bx = ((e2 * du1.x - e1 * du2.x) * inv).normalize_or_zero();
            if tx.length_squared() > 0.5 && bx.length_squared() > 0.5 {
                (tx, bx)
            } else {
                build_onb(geo_n)
            }
        } else {
            build_onb(geo_n)
        };
        Self {
            v0: t.v0,
            e1,
            e2,
            n0: t.n0,
            n1: t.n1,
            n2: t.n2,
            geo_n,
            tan,
            bitan,
            uv0: t.uv0,
            uv1: t.uv1,
            uv2: t.uv2,
            c0: t.c0,
            c1: t.c1,
            c2: t.c2,
            material: t.material,
            area: 0.5 * len,
        }
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        self.v0 + (self.e1 + self.e2) * (1.0 / 3.0)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Aabb {
    pub(crate) min: Vec3,
    pub(crate) max: Vec3,
}

impl Aabb {
    #[inline]
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }
    #[inline]
    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
    #[inline]
    fn grow_tri(&mut self, t: &FastTri) {
        self.grow_point(t.v0);
        self.grow_point(t.v0 + t.e1);
        self.grow_point(t.v0 + t.e2);
    }
    #[inline]
    fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
    #[inline]
    fn surface_area(&self) -> f32 {
        let e = self.max - self.min;
        if e.x < 0.0 || e.y < 0.0 || e.z < 0.0 {
            return 0.0;
        }
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }
    #[inline]
    fn longest_axis(&self) -> usize {
        let d = self.max - self.min;
        if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        }
    }
    #[inline]
    fn hit_dist(&self, origin: Vec3, inv_dir: Vec3, tmin: f32, tmax: f32) -> Option<f32> {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let tmin_v = t0.min(t1);
        let tmax_v = t0.max(t1);
        let near = tmin.max(tmin_v.x).max(tmin_v.y).max(tmin_v.z);
        let far = tmax.min(tmax_v.x).min(tmax_v.y).min(tmax_v.z);
        if far >= near {
            Some(near)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BvhNode {
    pub(crate) bounds: Aabb,
    pub(crate) left: i32,
    pub(crate) right: i32,
    pub(crate) first: u32,
    pub(crate) count: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct EmissiveEntry {
    pub(crate) tri_idx: usize,
    pub(crate) cdf: f32,
    pub(crate) weight: f32,
}

/// 2D marginal + conditional luminance CDF for HDRI importance sampling.
pub(crate) struct HdriCdf {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) marginal: Vec<f32>,
    pub(crate) conditional: Vec<f32>,
    pub(crate) total_weight: f32,
}

impl HdriCdf {
    fn build(width: u32, height: u32, data: &[[f32; 3]]) -> Option<Self> {
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || data.len() < w * h {
            return None;
        }
        let mut marginal = vec![0.0f32; h];
        let mut conditional = vec![0.0f32; w * h];
        let mut total_weight = 0.0f32;
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            let sin_theta = (v * std::f32::consts::PI).sin().max(1e-4);
            let mut row_sum = 0.0f32;
            let row_off = y * w;
            for x in 0..w {
                let rgb = data[row_off + x];
                let lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(1e-5);
                let wt = lum * sin_theta;
                row_sum += wt;
                conditional[row_off + x] = row_sum;
            }
            if row_sum > 0.0 {
                for x in 0..w {
                    conditional[row_off + x] /= row_sum;
                }
                conditional[row_off + w - 1] = 1.0;
            }
            total_weight += row_sum;
            marginal[y] = total_weight;
        }
        if total_weight <= 0.0 {
            return None;
        }
        for m in &mut marginal {
            *m /= total_weight;
        }
        if let Some(last) = marginal.last_mut() {
            *last = 1.0;
        }
        Some(Self {
            width,
            height,
            marginal,
            conditional,
            total_weight,
        })
    }

    fn sample(&self, u1: f32, u2: f32, jx: f32, jy: f32, data: &[[f32; 3]]) -> (Vec3, f32) {
        let w = self.width as usize;
        let h = self.height as usize;
        let y = self
            .marginal
            .partition_point(|c| *c < u1)
            .min(h - 1);
        let row = &self.conditional[y * w..(y + 1) * w];
        let x = row.partition_point(|c| *c < u2).min(w - 1);

        let u = (x as f32 + jx.clamp(0.0, 0.9999)) / w as f32;
        let v = (y as f32 + jy.clamp(0.0, 0.9999)) / h as f32;
        let lon = (u - 0.5) * std::f32::consts::TAU;
        let lat = (0.5 - v) * std::f32::consts::PI;
        let cos_lat = lat.cos();
        let dir = Vec3::new(cos_lat * lon.sin(), lat.sin(), cos_lat * lon.cos()).normalize();

        let rgb = data[y * w + x];
        let lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(1e-5);
        let pdf_omega = (lum / self.total_weight) * ((w * h) as f32)
            / (2.0 * std::f32::consts::PI * std::f32::consts::PI);
        (dir, pdf_omega.max(1e-6))
    }

    fn pdf(&self, dir: Vec3, data: &[[f32; 3]]) -> f32 {
        let w = self.width as usize;
        let h = self.height as usize;
        let lon = dir.x.atan2(dir.z);
        let lat = dir.y.clamp(-1.0, 1.0).asin();
        let u = (lon / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
        let v = (0.5 - lat / std::f32::consts::PI).clamp(0.0, 0.999999);
        let x = ((u * w as f32) as usize).min(w - 1);
        let y = ((v * h as f32) as usize).min(h - 1);
        let rgb = data[y * w + x];
        let lum = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]).max(1e-5);
        let pdf_omega = (lum / self.total_weight) * ((w * h) as f32)
            / (2.0 * std::f32::consts::PI * std::f32::consts::PI);
        pdf_omega.max(1e-6)
    }
}

pub(crate) struct GeoSkyLut {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) data: Vec<[f32; 3]>,
    pub(crate) flat: Vec<f32>,
    pub(crate) sun_vis: f32,
    pub(crate) sun_rgb: [f32; 3],
}

fn bake_geosky_lut_shared(params: &PtSkyParams) -> GeoSkyLut {
    let w = 256u32;
    let h = 128u32;
    let mut no_sun = *params;
    no_sun.with_sun = false;
    let sun_dir = params.sun_dir.normalize_or_zero();
    let el = params.elevation_deg;
    let sun_vis = if params.with_sun && el > -2.0 && params.sun_intensity > 25.0 {
        let s1 = arunika_core::sky::smoothstep(-2.0, 6.0, el);
        let s2 = arunika_core::sky::smoothstep(25.0, 5_000.0, params.sun_intensity);
        let haze_att = 1.0 - params.haze.clamp(0.0, 1.0) * 0.72;
        s1 * s2 * haze_att
    } else {
        0.0
    };
    let sun_rgb = arunika_core::sky::kelvin_to_linear_rgb(params.temperature_kelvin);

    let rows: Vec<Vec<[f32; 3]>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let v = (y as f32 + 0.5) / h as f32;
            let lat = (0.5 - v) * std::f32::consts::PI;
            let cos_lat = lat.cos();
            let sin_lat = lat.sin();
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let lon = (u - 0.5) * std::f32::consts::TAU;
                let dir = Vec3::new(cos_lat * lon.sin(), sin_lat, cos_lat * lon.cos()).normalize();
                let mut c = arunika_core::sky::sky_radiance_linear(dir, &no_sun);
                if sun_vis > 0.0 && params.clouds.amount < 0.05 {
                    let d = dir.dot(sun_dir).max(0.0);
                    let halo = (d.powf(10.0) * 0.22 + d.powf(72.0) * 0.65) * sun_vis;
                    c += Vec3::from_array(sun_rgb) * halo;
                }
                row.push([c.x, c.y, c.z]);
            }
            row
        })
        .collect();
    let n_px = (w * h) as usize;
    let mut data = Vec::with_capacity(n_px);
    let mut flat = Vec::with_capacity(n_px * 3);
    for r in rows {
        for rgb in r {
            data.push(rgb);
            flat.extend_from_slice(&rgb);
        }
    }
    GeoSkyLut {
        width: w,
        height: h,
        data,
        flat,
        sun_vis,
        sun_rgb,
    }
}

pub(crate) struct StudioBvh {
    pub(crate) nodes: Vec<BvhNode>,
    pub(crate) tris: Vec<FastTri>,
    pub(crate) root: usize,
    pub(crate) emissives: Vec<EmissiveEntry>,
    pub(crate) emissive_total_weight: f32,
    pub(crate) geosky_lut: Option<GeoSkyLut>,
    pub(crate) hdri_cdf: Option<HdriCdf>,
    pub(crate) portal_tris: Vec<u32>,
    pub(crate) portal_cdf: Vec<f32>,
    pub(crate) portal_total_area: f32,
    pub(crate) light_cdf: Vec<f32>,
    pub(crate) light_weights: Vec<f32>,
    pub(crate) light_total_weight: f32,
    pub(crate) edge_bevel_neighbors: Vec<[Option<Vec3>; 3]>,
}

static BVH_CACHE: Mutex<Option<(u64, Arc<StudioBvh>)>> = Mutex::new(None);

#[inline]
fn hash_vec3(v: Vec3, h: &mut DefaultHasher) {
    v.x.to_bits().hash(h);
    v.y.to_bits().hash(h);
    v.z.to_bits().hash(h);
}

pub(crate) fn compute_scene_fingerprint(scene: &PtScene) -> u64 {
    let mut h = DefaultHasher::new();
    scene.cache_key.hash(&mut h);
    scene.triangles.len().hash(&mut h);
    scene.materials.len().hash(&mut h);
    scene.lights.len().hash(&mut h);
    scene.textures.len().hash(&mut h);
    for tex in &scene.textures {
        (Arc::as_ptr(tex) as usize).hash(&mut h);
        tex.width().hash(&mut h);
        tex.height().hash(&mut h);
    }
    scene.env.env_intensity.to_bits().hash(&mut h);
    scene.env.sky_scale.to_bits().hash(&mut h);
    scene.env.exposure_gain.to_bits().hash(&mut h);
    scene.env.transparent_bg.hash(&mut h);
    scene.env.fog_enabled.hash(&mut h);
    scene.env.fog_density.to_bits().hash(&mut h);
    scene.env.fog_height_falloff.to_bits().hash(&mut h);
    scene.env.fog_base_height.to_bits().hash(&mut h);
    scene.env.fog_mie_g.to_bits().hash(&mut h);
    hash_vec3(scene.env.fog_color, &mut h);
    scene.env.sun_dir.map(|d| [d.x.to_bits(), d.y.to_bits(), d.z.to_bits()]).hash(&mut h);
    hash_vec3(scene.env.sun_color, &mut h);
    scene.env.sun_strength.to_bits().hash(&mut h);
    scene.env.sun_angular_radius.to_bits().hash(&mut h);
    scene.env.section_plane.map(|p| p.map(f32::to_bits)).hash(&mut h);
    match &scene.env.sky {
        PtSkyMode::SolidColor(c) => {
            0u8.hash(&mut h);
            hash_vec3(*c, &mut h);
        }
        PtSkyMode::GeoSky(p) => {
            1u8.hash(&mut h);
            hash_vec3(p.sun_dir, &mut h);
            p.elevation_deg.to_bits().hash(&mut h);
            p.sun_intensity.to_bits().hash(&mut h);
            p.temperature_kelvin.to_bits().hash(&mut h);
            p.haze.to_bits().hash(&mut h);
            p.with_sun.hash(&mut h);
            p.clouds.amount.to_bits().hash(&mut h);
            p.clouds.mid.to_bits().hash(&mut h);
            p.clouds.cirrus.to_bits().hash(&mut h);
            p.clouds.seed.hash(&mut h);
            (p.clouds.kind as u8).hash(&mut h);
        }
        PtSkyMode::Hdri { width, height, data } => {
            2u8.hash(&mut h);
            width.hash(&mut h);
            height.hash(&mut h);
            data.len().hash(&mut h);
            if !data.is_empty() {
                for &idx in &[0usize, data.len() / 3, (data.len() * 2) / 3, data.len() - 1] {
                    data[idx].map(f32::to_bits).hash(&mut h);
                }
            }
        }
    }
    for m in &scene.materials {
        hash_vec3(m.albedo, &mut h);
        m.roughness.to_bits().hash(&mut h);
        m.metallic.to_bits().hash(&mut h);
        m.specular.to_bits().hash(&mut h);
        hash_vec3(m.specular_tint, &mut h);
        m.clearcoat.to_bits().hash(&mut h);
        m.opacity.to_bits().hash(&mut h);
        m.transmission.to_bits().hash(&mut h);
        m.ior.to_bits().hash(&mut h);
        m.alpha_mask.to_bits().hash(&mut h);
        m.base_has_alpha.hash(&mut h);
        m.base_tex.hash(&mut h);
        m.normal_tex.hash(&mut h);
        m.normal_scale.to_bits().hash(&mut h);
        m.normal_flip_y.hash(&mut h);
        m.metal_rough_tex.hash(&mut h);
        m.ao_tex.hash(&mut h);
        m.ao_strength.to_bits().hash(&mut h);
        m.uv_mat.map(f32::to_bits).hash(&mut h);
        m.uv_offset.map(f32::to_bits).hash(&mut h);
        m.is_ground.hash(&mut h);
        m.emissive.hash(&mut h);
        hash_vec3(m.emissive_color, &mut h);
        m.emissive_intensity.to_bits().hash(&mut h);
        m.emissive_fixture_visible.hash(&mut h);
        m.unlit.hash(&mut h);
        (m.cull as u8).hash(&mut h);
        m.edge_bevel_mm.to_bits().hash(&mut h);
        m.thin_walled.hash(&mut h);
    }
    for l in &scene.lights {
        (l.kind as u8).hash(&mut h);
        hash_vec3(l.position, &mut h);
        hash_vec3(l.direction, &mut h);
        hash_vec3(l.right, &mut h);
        hash_vec3(l.up, &mut h);
        hash_vec3(l.color, &mut h);
        l.power.to_bits().hash(&mut h);
        l.range.to_bits().hash(&mut h);
        l.width.to_bits().hash(&mut h);
        l.height.to_bits().hash(&mut h);
        l.radius.to_bits().hash(&mut h);
        l.inner_cos.to_bits().hash(&mut h);
        l.outer_cos.to_bits().hash(&mut h);
        l.cast_shadow.hash(&mut h);
        l.light_only.hash(&mut h);
        l.ies_lut.as_ref().map(|lut| [lut[0].to_bits(), lut[45].to_bits(), lut[90].to_bits()]).hash(&mut h);
    }
    if scene.cache_key == 0 {
        for t in &scene.triangles {
            hash_vec3(t.v0, &mut h);
            hash_vec3(t.v1, &mut h);
            hash_vec3(t.v2, &mut h);
            t.material.hash(&mut h);
        }
    } else if !scene.triangles.is_empty() {
        let n = scene.triangles.len();
        for &idx in &[0usize, n / 2, n - 1] {
            let t = &scene.triangles[idx];
            hash_vec3(t.v0, &mut h);
            hash_vec3(t.v1, &mut h);
            hash_vec3(t.v2, &mut h);
            t.material.hash(&mut h);
        }
    }
    h.finish()
}

pub(crate) fn get_or_build_bvh(scene: &PtScene) -> (u64, Arc<StudioBvh>) {
    let key = compute_scene_fingerprint(scene);
    if let Ok(guard) = BVH_CACHE.lock() {
        if let Some((cached_key, cached_bvh)) = guard.as_ref() {
            if *cached_key == key {
                return (key, cached_bvh.clone());
            }
        }
    }
    let built = Arc::new(StudioBvh::build(scene));
    if let Ok(mut guard) = BVH_CACHE.lock() {
        *guard = Some((key, built.clone()));
    }
    (key, built)
}

struct HitInfo {
    t: f32,
    point: Vec3,
    normal: Vec3,
    geo_normal: Vec3,
    tan: Vec3,
    bitan: Vec3,
    front_face: bool,
    uv: Vec2,
    vcol: Vec3,
    material: usize,
    tri_idx: usize,
}

#[inline]
fn quantize_pos(p: Vec3) -> [i32; 3] {
    [
        (p.x * 2000.0).round() as i32,
        (p.y * 2000.0).round() as i32,
        (p.z * 2000.0).round() as i32,
    ]
}

#[inline]
fn edge_key(a: [i32; 3], b: [i32; 3]) -> ([i32; 3], [i32; 3]) {
    if a <= b { (a, b) } else { (b, a) }
}

impl StudioBvh {
    fn build(scene: &PtScene) -> Self {
        let mut raw_tris: Vec<FastTri> = scene.triangles.iter().map(FastTri::from_pt).collect();
        let n = raw_tris.len();
        let mut nodes = Vec::new();
        let root = if n > 0 {
            nodes.reserve(n / 2 + 1);
            Self::build_node(&mut raw_tris, &mut nodes, 0, n, 0)
        } else {
            0
        };

        // Build the emissive-triangle CDF for Direct Emissive Sampling (NEE).
        let mut emissives = Vec::new();
        let mut total_w = 0.0f32;
        for (idx, t) in raw_tris.iter().enumerate() {
            let m = &scene.materials[t.material];
            if m.emissive && m.emissive_intensity > 0.0 && t.area > 1e-6 {
                let lum = (0.2126 * m.emissive_color.x
                    + 0.7152 * m.emissive_color.y
                    + 0.0722 * m.emissive_color.z)
                    .max(0.05);
                let w = t.area * m.emissive_intensity * lum;
                total_w += w;
                emissives.push(EmissiveEntry {
                    tri_idx: idx,
                    cdf: total_w,
                    weight: w,
                });
            }
        }
        if total_w > 0.0 {
            for e in &mut emissives {
                e.cdf /= total_w;
            }
        }

        // Build GeoSky LUT (shared with GPU) & 2D marginal/conditional CDF for both GeoSky and HDRI.
        let (geosky_lut, hdri_cdf) = match &scene.env.sky {
            PtSkyMode::Hdri { width, height, data } => {
                (None, HdriCdf::build(*width, *height, data))
            }
            PtSkyMode::GeoSky(params) => {
                let lut = bake_geosky_lut_shared(params);
                let cdf = HdriCdf::build(lut.width, lut.height, &lut.data);
                (Some(lut), cdf)
            }
            PtSkyMode::SolidColor(_) => (None, None),
        };

        // Detect architectural window portals (large transmissive glazing panels) for interior NEE.
        const MAX_PORTALS: usize = 32;
        let mut portal_cands: Vec<(u32, f32)> = raw_tris
            .iter()
            .enumerate()
            .filter_map(|(idx, t)| {
                let m = &scene.materials[t.material];
                if m.transmission > 0.3 && t.area > 0.05 && !m.emissive {
                    Some((idx as u32, t.area))
                } else {
                    None
                }
            })
            .collect();
        portal_cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        portal_cands.truncate(MAX_PORTALS);
        let mut portal_tris = Vec::with_capacity(portal_cands.len());
        let mut portal_cdf = Vec::with_capacity(portal_cands.len());
        let mut portal_total_area = 0.0f32;
        for (ti, area) in portal_cands {
            portal_total_area += area;
            portal_tris.push(ti);
            portal_cdf.push(portal_total_area);
        }
        if portal_total_area > 0.0 {
            for c in &mut portal_cdf {
                *c /= portal_total_area;
            }
            if let Some(last) = portal_cdf.last_mut() {
                *last = 1.0;
            }
        }

        // Build power-weighted CDF over artificial lights for RIS when > 4 lights.
        let mut light_weights = Vec::with_capacity(scene.lights.len());
        let mut light_cdf = Vec::with_capacity(scene.lights.len());
        let mut light_total_weight = 0.0f32;
        for l in &scene.lights {
            let lum = (0.2126 * l.color.x + 0.7152 * l.color.y + 0.0722 * l.color.z).max(0.05);
            let w = if l.power > 0.0 { (l.power * lum).max(1e-5) } else { 0.0 };
            light_weights.push(w);
            light_total_weight += w;
            light_cdf.push(light_total_weight);
        }
        if light_total_weight > 0.0 {
            for c in &mut light_cdf {
                *c /= light_total_weight;
            }
            if let Some(last) = light_cdf.last_mut() {
                *last = 1.0;
            }
        }

        // Build edge neighbor normals ONLY when at least one material enables rounded-edge bevel.
        let needs_bevel = !raw_tris.is_empty()
            && scene.materials.iter().any(|m| m.edge_bevel_mm > 0.0);
        let edge_bevel_neighbors = if needs_bevel {
            let mut edge_map: HashMap<([i32; 3], [i32; 3]), Vec<(usize, u8, Vec3)>> =
                HashMap::with_capacity(raw_tris.len());
            for (ti, t) in raw_tris.iter().enumerate() {
                let v0 = quantize_pos(t.v0);
                let v1 = quantize_pos(t.v0 + t.e1);
                let v2 = quantize_pos(t.v0 + t.e2);
                edge_map.entry(edge_key(v0, v1)).or_default().push((ti, 0, t.geo_n));
                edge_map.entry(edge_key(v1, v2)).or_default().push((ti, 1, t.geo_n));
                edge_map.entry(edge_key(v2, v0)).or_default().push((ti, 2, t.geo_n));
            }
            let mut nb = vec![[None, None, None]; raw_tris.len()];
            for entries in edge_map.values() {
                if entries.len() < 2 {
                    continue;
                }
                for &(ti, slot, ni) in entries {
                    if scene.materials[raw_tris[ti].material].edge_bevel_mm <= 0.0 {
                        continue;
                    }
                    for &(tj, _, nj) in entries {
                        if ti == tj {
                            continue;
                        }
                        let d = ni.dot(nj);
                        if d < 0.96 && d > -0.9 {
                            nb[ti][slot as usize] = Some(nj);
                            break;
                        }
                    }
                }
            }
            nb
        } else {
            Vec::new()
        };

        Self {
            nodes,
            tris: raw_tris,
            root,
            emissives,
            emissive_total_weight: total_w,
            geosky_lut,
            hdri_cdf,
            portal_tris,
            portal_cdf,
            portal_total_area,
            light_cdf,
            light_weights,
            light_total_weight,
            edge_bevel_neighbors,
        }
    }

    fn build_node(
        tris: &mut [FastTri],
        nodes: &mut Vec<BvhNode>,
        start: usize,
        end: usize,
        depth: usize,
    ) -> usize {
        let count = end - start;
        let mut bounds = Aabb::empty();
        let mut cbounds = Aabb::empty();
        for t in &tris[start..end] {
            bounds.grow_tri(t);
            cbounds.grow_point(t.centroid());
        }
        if count <= 4 || depth >= 28 {
            let id = nodes.len();
            nodes.push(BvhNode {
                bounds,
                left: -1,
                right: -1,
                first: start as u32,
                count: count as u32,
            });
            return id;
        }

        const BINS: usize = 12;
        let parent_area = bounds.surface_area();
        let mut best_cost = f32::INFINITY;
        let mut best_axis = cbounds.longest_axis();
        let mut best_split_pos = 0.0f32;

        if parent_area > 1e-12 {
            for axis in 0..3 {
                let cmin = cbounds.min[axis];
                let cmax = cbounds.max[axis];
                let span = cmax - cmin;
                if span <= 1e-6 {
                    continue;
                }
                let scale = BINS as f32 / span;
                let mut bin_bounds = [Aabb::empty(); BINS];
                let mut bin_counts = [0usize; BINS];
                for t in &tris[start..end] {
                    let c = t.centroid()[axis];
                    let b = (((c - cmin) * scale) as usize).min(BINS - 1);
                    bin_bounds[b].grow_tri(t);
                    bin_counts[b] += 1;
                }

                let mut left_area = [0.0f32; BINS - 1];
                let mut left_count = [0usize; BINS - 1];
                let mut l_box = Aabb::empty();
                let mut l_sum = 0usize;
                for i in 0..(BINS - 1) {
                    if bin_counts[i] > 0 {
                        l_box = l_box.union(&bin_bounds[i]);
                    }
                    l_sum += bin_counts[i];
                    left_area[i] = l_box.surface_area();
                    left_count[i] = l_sum;
                }

                let mut r_box = Aabb::empty();
                let mut r_sum = 0usize;
                for i in (1..BINS).rev() {
                    if bin_counts[i] > 0 {
                        r_box = r_box.union(&bin_bounds[i]);
                    }
                    r_sum += bin_counts[i];
                    let lc = left_count[i - 1];
                    if lc > 0 && r_sum > 0 {
                        let cost = 1.0
                            + (lc as f32 * left_area[i - 1] + r_sum as f32 * r_box.surface_area())
                                / parent_area;
                        if cost < best_cost {
                            best_cost = cost;
                            best_axis = axis;
                            best_split_pos = cmin + (i as f32) / scale;
                        }
                    }
                }
            }
        }

        let mut mid = start;
        if best_cost.is_finite() {
            let slice = &mut tris[start..end];
            let mut i = 0usize;
            let mut j = slice.len();
            while i < j {
                if slice[i].centroid()[best_axis] < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    slice.swap(i, j);
                }
            }
            mid = start + i;
        }
        if mid == start || mid == end {
            let axis = cbounds.longest_axis();
            mid = (start + end) / 2;
            tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
                a.centroid()[axis]
                    .partial_cmp(&b.centroid()[axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }

        let id = nodes.len();
        nodes.push(BvhNode {
            bounds,
            left: -1,
            right: -1,
            first: 0,
            count: 0,
        });
        let left = Self::build_node(tris, nodes, start, mid, depth + 1);
        let right = Self::build_node(tris, nodes, mid, end, depth + 1);
        nodes[id].left = left as i32;
        nodes[id].right = right as i32;
        id
    }

    #[inline]
    fn intersect(&self, scene: &PtScene, origin: Vec3, dir: Vec3, max_t: f32) -> Option<HitInfo> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { 1e12 },
        );
        let mut best_t = max_t;
        let mut best: Option<HitInfo> = None;
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[sp] = self.root;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if node.bounds.hit_dist(origin, inv_dir, 1e-4, best_t).is_none() {
                continue;
            }
            if node.left < 0 {
                let first = node.first as usize;
                let end = first + node.count as usize;
                for tri_idx in first..end {
                    let tri = &self.tris[tri_idx];
                    let p = dir.cross(tri.e2);
                    let det = tri.e1.dot(p);
                    if det.abs() < 1e-9 {
                        continue;
                    }
                    // Respect CullMode for SketchUp front/back variants
                    // (in `build_model`, both Front/Back variants use Face::Back ->
                    // only triangles facing the incoming ray `det > 0` are shown).
                    let mat = &scene.materials[tri.material];
                    if mat.cull != CullMode::Both && det < 0.0 {
                        continue;
                    }
                    let inv = 1.0 / det;
                    let tvec = origin - tri.v0;
                    let bu = tvec.dot(p) * inv;
                    if !(0.0..=1.0).contains(&bu) {
                        continue;
                    }
                    let q = tvec.cross(tri.e1);
                    let bv = dir.dot(q) * inv;
                    if bv < 0.0 || bu + bv > 1.0 {
                        continue;
                    }
                    let t = tri.e2.dot(q) * inv;
                    if t <= 1e-4 || t >= best_t {
                        continue;
                    }
                    let hit_pt = origin + dir * t;
                    if let Some(sp) = scene.env.section_plane {
                        if sp[0] * hit_pt.x + sp[1] * hit_pt.y + sp[2] * hit_pt.z + sp[3] > 0.0 {
                            continue;
                        }
                    }
                    let bw = 1.0 - bu - bv;
                    let raw_uv = tri.uv0 * bw + tri.uv1 * bu + tri.uv2 * bv;
                    let uv = apply_uv_transform(mat, raw_uv);
                    // Check the PNG alpha cutout on the direct hit so leaf/logo holes let light through!
                    if mat.base_has_alpha || mat.alpha_mask > 0.0 {
                        let cutoff = if mat.alpha_mask > 0.0 {
                            mat.alpha_mask
                        } else {
                            0.5
                        };
                        let (_, alpha) = sample_base_rgba(mat, uv, &scene.textures);
                        if alpha < cutoff {
                            continue;
                        }
                    }
                    best_t = t;
                    let front_face = tri.geo_n.dot(dir) < 0.0;
                    let mut n = (tri.n0 * bw + tri.n1 * bu + tri.n2 * bv).normalize_or_zero();
                    if n.length_squared() < 0.5 {
                        n = tri.geo_n;
                    }
                    let geo_n = if front_face { tri.geo_n } else { -tri.geo_n };
                    if n.dot(geo_n) < 0.0 {
                        n = -n;
                    }
                    let vcol = tri.c0 * bw + tri.c1 * bu + tri.c2 * bv;
                    best = Some(HitInfo {
                        t,
                        point: hit_pt,
                        normal: n,
                        geo_normal: geo_n,
                        tan: tri.tan,
                        bitan: tri.bitan,
                        front_face,
                        uv,
                        vcol,
                        material: tri.material,
                        tri_idx,
                    });
                }
            } else {
                let l = node.left as usize;
                let r = node.right as usize;
                let dl = self.nodes[l].bounds.hit_dist(origin, inv_dir, 1e-4, best_t);
                let dr = self.nodes[r].bounds.hit_dist(origin, inv_dir, 1e-4, best_t);
                match (dl, dr) {
                    (Some(tl), Some(tr)) => {
                        // Push the farther one first so the nearer one is processed first.
                        if sp + 2 <= 64 {
                            if tl < tr {
                                stack[sp] = r;
                                stack[sp + 1] = l;
                            } else {
                                stack[sp] = l;
                                stack[sp + 1] = r;
                            }
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < 64 {
                            stack[sp] = l;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < 64 {
                            stack[sp] = r;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Sampling, Texture, Sky & BSDF helpers
// ---------------------------------------------------------------------------

#[inline]
fn apply_uv_transform(mat: &PtMaterial, uv: Vec2) -> Vec2 {
    Vec2::new(
        mat.uv_mat[0] * uv.x + mat.uv_mat[1] * uv.y + mat.uv_offset[0],
        mat.uv_mat[2] * uv.x + mat.uv_mat[3] * uv.y + mat.uv_offset[1],
    )
}

#[inline]
fn sample_tex_bilinear(
    tex_idx: usize,
    uv: Vec2,
    textures: &[Arc<RgbaImage>],
    srgb: bool,
) -> Option<[f32; 4]> {
    let img = textures.get(tex_idx)?;
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return None;
    }
    let u = uv.x.rem_euclid(1.0);
    let v = uv.y.rem_euclid(1.0);
    let fx = u * w as f32 - 0.5;
    let fy = v * h as f32 - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let iw = w as i32;
    let ih = h as i32;
    let x0w = x0.rem_euclid(iw) as u32;
    let x1w = (x0 + 1).rem_euclid(iw) as u32;
    let y0w = y0.rem_euclid(ih) as u32;
    let y1w = (y0 + 1).rem_euclid(ih) as u32;

    let read = |x: u32, y: u32| -> [f32; 4] {
        let p = img.get_pixel(x, y).0;
        if srgb {
            [
                srgb_to_linear(p[0] as f32 / 255.0),
                srgb_to_linear(p[1] as f32 / 255.0),
                srgb_to_linear(p[2] as f32 / 255.0),
                p[3] as f32 / 255.0,
            ]
        } else {
            [
                p[0] as f32 / 255.0,
                p[1] as f32 / 255.0,
                p[2] as f32 / 255.0,
                p[3] as f32 / 255.0,
            ]
        }
    };
    let c00 = read(x0w, y0w);
    let c10 = read(x1w, y0w);
    let c01 = read(x0w, y1w);
    let c11 = read(x1w, y1w);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    Some([
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
        c00[3] * w00 + c10[3] * w10 + c01[3] * w01 + c11[3] * w11,
    ])
}

#[inline]
fn sample_base_rgba(mat: &PtMaterial, uv: Vec2, textures: &[Arc<RgbaImage>]) -> (Vec3, f32) {
    let Some(ti) = mat.base_tex else {
        return (mat.albedo, 1.0);
    };
    let Some(rgba) = sample_tex_bilinear(ti, uv, textures, true) else {
        return (mat.albedo, 1.0);
    };
    (Vec3::new(rgba[0], rgba[1], rgba[2]) * mat.albedo, rgba[3])
}

#[inline]
fn sample_shading_normal(mat: &PtMaterial, hit: &HitInfo, textures: &[Arc<RgbaImage>]) -> Vec3 {
    let Some(ni) = mat.normal_tex else {
        return hit.normal;
    };
    let Some(nrm) = sample_tex_bilinear(ni, hit.uv, textures, false) else {
        return hit.normal;
    };
    let n = hit.normal;
    let mut t = (hit.tan - n * n.dot(hit.tan)).normalize_or_zero();
    if t.length_squared() < 0.25 {
        t = build_onb(n).0;
    }
    let mut b = n.cross(t).normalize_or_zero();
    if b.dot(hit.bitan) > 0.0 {
        b = -b;
    }
    let tx = (nrm[0] * 2.0 - 1.0) * mat.normal_scale;
    let ty_raw = if mat.normal_flip_y {
        -(nrm[1] * 2.0 - 1.0)
    } else {
        nrm[1] * 2.0 - 1.0
    };
    let ty = ty_raw * mat.normal_scale;
    let tz = (nrm[2] * 2.0 - 1.0).max(0.05);
    let mut perturbed = (t * tx + b * ty + n * tz).normalize_or_zero();
    if perturbed.length_squared() < 0.5 {
        return n;
    }
    if perturbed.dot(hit.geo_normal) < 0.05 {
        perturbed = (perturbed - hit.geo_normal * (perturbed.dot(hit.geo_normal) - 0.05)).normalize_or_zero();
    }
    perturbed
}

#[inline]
fn sample_metal_rough_ao(
    mat: &PtMaterial,
    uv: Vec2,
    textures: &[Arc<RgbaImage>],
) -> (f32, f32, f32) {
    let mut rough = mat.roughness;
    let mut metallic = mat.metallic;
    if let Some(mri) = mat.metal_rough_tex {
        if let Some(mr) = sample_tex_bilinear(mri, uv, textures, false) {
            rough *= mr[1];
            metallic *= mr[2];
        }
    }
    let mut ao = 1.0f32;
    if let Some(aoi) = mat.ao_tex {
        if let Some(a_px) = sample_tex_bilinear(aoi, uv, textures, false) {
            ao = 1.0 - mat.ao_strength.clamp(0.0, 1.0) * (1.0 - a_px[0].clamp(0.0, 1.0));
        }
    }
    (rough.clamp(0.005, 1.0), metallic.clamp(0.0, 1.0), ao.clamp(0.0, 1.0))
}

#[inline]
fn eval_sky(dir: Vec3, env: &PtEnvironment) -> Vec3 {
    let base = match &env.sky {
        PtSkyMode::SolidColor(c) => *c,
        PtSkyMode::Hdri { width, height, data } => {
            if *width == 0 || *height == 0 || data.is_empty() {
                Vec3::splat(0.3)
            } else {
                let lon = dir.x.atan2(dir.z);
                let lat = dir.y.clamp(-1.0, 1.0).asin();
                let u = (lon / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
                let v = (0.5 - lat / std::f32::consts::PI).clamp(0.0, 1.0);
                let fw = *width as f32;
                let fh = *height as f32;
                let fx = u * fw - 0.5;
                let fy = (v * fh - 0.5).clamp(0.0, (fh - 1.0).max(0.0));
                let x0 = fx.floor() as i32;
                let y0 = fy.floor() as i32;
                let tx = (fx - x0 as f32).clamp(0.0, 1.0);
                let ty = (fy - y0 as f32).clamp(0.0, 1.0);
                let iw = *width as i32;
                let x0w = x0.rem_euclid(iw) as usize;
                let x1w = (x0 + 1).rem_euclid(iw) as usize;
                let y0w = (y0.clamp(0, (*height - 1) as i32)) as usize;
                let y1w = ((y0 + 1).clamp(0, (*height - 1) as i32)) as usize;
                let w = *width as usize;
                let p00 = Vec3::from_array(data[y0w * w + x0w]);
                let p10 = Vec3::from_array(data[y0w * w + x1w]);
                let p01 = Vec3::from_array(data[y1w * w + x0w]);
                let p11 = Vec3::from_array(data[y1w * w + x1w]);
                p00 * ((1.0 - tx) * (1.0 - ty))
                    + p10 * (tx * (1.0 - ty))
                    + p01 * ((1.0 - tx) * ty)
                    + p11 * (tx * ty)
            }
        }
        PtSkyMode::GeoSky(params) => arunika_core::sky::sky_radiance_linear(dir, params),
    };
    base * env.env_intensity * env.sky_scale
}

#[inline]
fn build_onb(n: Vec3) -> (Vec3, Vec3) {
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let t = up.cross(n).normalize();
    let b = n.cross(t);
    (t, b)
}

#[inline]
fn cosine_hemisphere(n: Vec3, rng: &mut SmallRng) -> Vec3 {
    let r1 = rng.random::<f32>();
    let r2 = rng.random::<f32>();
    let phi = std::f32::consts::TAU * r1;
    let sin_theta = r2.sqrt();
    let cos_theta = (1.0 - r2).sqrt();
    let (t, b) = build_onb(n);
    (t * (phi.cos() * sin_theta) + b * (phi.sin() * sin_theta) + n * cos_theta).normalize()
}

#[inline]
fn random_in_unit_sphere(rng: &mut SmallRng) -> Vec3 {
    loop {
        let v = Vec3::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        );
        if v.length_squared() < 1.0 {
            return v;
        }
    }
}

#[inline]
fn reflect(v: Vec3, n: Vec3) -> Vec3 {
    v - 2.0 * v.dot(n) * n
}

#[inline]
fn refract(uv: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let cos_theta = (-uv).dot(n).min(1.0);
    let sin2_t = eta * eta * (1.0 - cos_theta * cos_theta);
    if sin2_t > 1.0 {
        return None;
    }
    let r_perp = eta * (uv + cos_theta * n);
    let r_par = -(1.0 - r_perp.length_squared()).max(0.0).sqrt() * n;
    Some((r_perp + r_par).normalize())
}

#[inline]
fn schlick(cos_theta: f32, f0: f32) -> f32 {
    let c = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    f0 + (1.0 - f0) * c
}

#[inline]
fn schlick_vec3(cos_theta: f32, f0: Vec3) -> Vec3 {
    let c = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    f0 + (Vec3::ONE - f0) * c
}

#[inline]
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if denom > 1e-12 {
        a2 / denom
    } else {
        0.0
    }
}

#[inline]
fn ggx_d(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * denom * denom).max(1e-8)
}

#[inline]
fn smith_g1_ggx(ndotx: f32, alpha: f32) -> f32 {
    let nx = ndotx.clamp(0.0, 1.0);
    let a2 = alpha * alpha;
    let denom = nx + (a2 + (1.0 - a2) * nx * nx).max(0.0).sqrt();
    (2.0 * nx / denom.max(1e-6)).clamp(0.0, 1.0)
}

#[inline]
fn smith_g2_ggx(ndotl: f32, ndotv: f32, alpha: f32) -> f32 {
    let nl = ndotl.clamp(0.0, 1.0);
    let nv = ndotv.clamp(0.0, 1.0);
    let a2 = alpha * alpha;
    let gl = nv * (a2 + (1.0 - a2) * nl * nl).max(0.0).sqrt();
    let gv = nl * (a2 + (1.0 - a2) * nv * nv).max(0.0).sqrt();
    (2.0 * nl * nv / (gl + gv).max(1e-6)).clamp(0.0, 1.0)
}

/// Heitz (2018) GGX Visible Normal Distribution Function importance sampler.
#[inline]
fn sample_ggx_vndf(n: Vec3, wo: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let (t, b) = build_onb(n);
    let wo_local = Vec3::new(t.dot(wo), b.dot(wo), n.dot(wo).max(1e-4)).normalize();
    let vh = Vec3::new(alpha * wo_local.x, alpha * wo_local.y, wo_local.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-7 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);
    let r = u1.clamp(0.0, 0.99999).sqrt();
    let phi = std::f32::consts::TAU * u2;
    let t_p1 = r * phi.cos();
    let mut t_p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    t_p2 = (1.0 - s) * (1.0 - t_p1 * t_p1).max(0.0).sqrt() + s * t_p2;
    let nh = t1 * t_p1 + t2 * t_p2 + vh * (1.0 - t_p1 * t_p1 - t_p2 * t_p2).max(0.0).sqrt();
    let h_local = Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize_or_zero();
    (t * h_local.x + b * h_local.y + n * h_local.z).normalize_or_zero()
}

/// Evaluate combined opaque surface BRDF (`f_diff + f_ggx + f_clearcoat`) and
/// effective BSDF PDF for MIS against area lights / emissives.
#[inline]
fn eval_surface_brdf_and_pdf(
    n: Vec3,
    wo: Vec3,
    wi: Vec3,
    albedo: Vec3,
    rough: f32,
    metallic: f32,
    specular: f32,
    specular_tint: Vec3,
    clearcoat: f32,
) -> (Vec3, f32) {
    let ndotl = n.dot(wi).max(0.0);
    let ndotv = n.dot(wo).max(1e-4);
    if ndotl <= 0.0 {
        return (Vec3::ZERO, 0.0);
    }
    let h = (wo + wi).normalize_or_zero();
    let ndoth = n.dot(h).max(0.0);
    let vdoth = wo.dot(h).max(0.0);

    let dielectric_f0 = Vec3::splat((0.08 * specular).clamp(0.01, 0.16)) * specular_tint;
    let f0 = dielectric_f0.lerp(albedo, metallic);
    let f_spec = schlick_vec3(vdoth, f0);
    let alpha = (rough * rough).max(0.004);
    let d = ggx_d(ndoth, alpha);
    let g2 = smith_g2_ggx(ndotl, ndotv, alpha);
    let g1v = smith_g1_ggx(ndotv, alpha);
    let brdf_spec = f_spec * (d * g2 / (4.0 * ndotl * ndotv).max(1e-4));
    let pdf_spec = (d * g1v) / (4.0 * ndotv).max(1e-4);

    let coat_weight = if clearcoat > 0.02 { clearcoat.clamp(0.0, 1.0) } else { 0.0 };
    let (brdf_coat, coat_f, pdf_coat) = if coat_weight > 0.0 {
        let cf = schlick(vdoth, 0.04) * coat_weight;
        let c_alpha = 0.025;
        let cd = ggx_d(ndoth, c_alpha);
        let cg2 = smith_g2_ggx(ndotl, ndotv, c_alpha);
        let cg1v = smith_g1_ggx(ndotv, c_alpha);
        (
            Vec3::splat(cf * cd * cg2 / (4.0 * ndotl * ndotv).max(1e-4)),
            cf,
            (cd * cg1v) / (4.0 * ndotv).max(1e-4),
        )
    } else {
        (Vec3::ZERO, 0.0, 0.0)
    };

    let kd = (Vec3::ONE - f_spec) * (1.0 - metallic) * (1.0 - coat_f);
    let brdf_diff = kd * albedo * std::f32::consts::FRAC_1_PI;
    let pdf_diff = ndotl * std::f32::consts::FRAC_1_PI;

    let coat_prob = if coat_weight > 0.0 {
        (schlick(ndotv, 0.04) * coat_weight).clamp(0.0, 0.9)
    } else {
        0.0
    };
    let spec_prob = (metallic + (1.0 - metallic) * schlick(ndotv, (0.08 * specular).clamp(0.01, 0.16))).clamp(0.05, 0.98);
    let w_coat = coat_prob;
    let w_spec = (1.0 - coat_prob) * spec_prob;
    let w_diff = (1.0 - coat_prob) * (1.0 - spec_prob);

    let brdf_total = (brdf_diff + brdf_spec * (1.0 - coat_f)) + brdf_coat;
    let pdf_total = w_coat * pdf_coat + w_spec * pdf_spec + w_diff * pdf_diff;
    (brdf_total, pdf_total.max(1e-5))
}

struct AnalyticLightHit {
    t: f32,
    radiance: Vec3,
    pdf_nee: f32,
    is_delta: bool,
}

fn intersect_analytic_lights(
    scene: &PtScene,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
) -> Option<AnalyticLightHit> {
    let mut best_t = max_t;
    let mut best: Option<AnalyticLightHit> = None;

    for light in &scene.lights {
        if light.light_only || light.power <= 0.0 {
            continue;
        }
        match light.kind {
            PtLightKind::Rect | PtLightKind::Strip => {
                let denom = dir.dot(light.direction);
                if denom >= -1e-4 {
                    continue;
                }
                let t = (light.position - origin).dot(light.direction) / denom;
                if t <= 1e-3 || t >= best_t || t > light.range * 2.0 {
                    continue;
                }
                let p = origin + dir * t;
                let rel = p - light.position;
                let dx = rel.dot(light.right);
                let dy = rel.dot(light.up);
                if dx.abs() <= light.width * 0.5 && dy.abs() <= light.height * 0.5 {
                    let area = (light.width * light.height).max(0.01);
                    let cos_emit = (-denom).max(1e-4);
                    best_t = t;
                    best = Some(AnalyticLightHit {
                        t,
                        radiance: light.color * (light.power / area).min(35.0),
                        pdf_nee: (t * t) / (area * cos_emit),
                        is_delta: false,
                    });
                }
            }
            PtLightKind::Disc | PtLightKind::Spot => {
                let denom = dir.dot(light.direction);
                if denom >= -1e-4 {
                    continue;
                }
                let t = (light.position - origin).dot(light.direction) / denom;
                if t <= 1e-3 || t >= best_t || t > light.range * 2.0 {
                    continue;
                }
                let cos_emit = -denom;
                if light.kind == PtLightKind::Spot && cos_emit < light.outer_cos {
                    continue;
                }
                let p = origin + dir * t;
                let r = light.radius.max(0.03);
                if (p - light.position).length_squared() <= r * r {
                    let area = (std::f32::consts::PI * r * r).max(0.005);
                    best_t = t;
                    best = Some(AnalyticLightHit {
                        t,
                        radiance: light.color * (light.power / area).min(35.0),
                        pdf_nee: (t * t) / (area * cos_emit.max(1e-4)),
                        is_delta: false,
                    });
                }
            }
            PtLightKind::Point => {
                let r = light.radius.clamp(0.03, 0.25);
                let oc = origin - light.position;
                let b = oc.dot(dir);
                let c = oc.length_squared() - r * r;
                let disc = b * b - c;
                if disc <= 0.0 {
                    continue;
                }
                let t = -b - disc.sqrt();
                if t <= 1e-3 || t >= best_t || t > light.range * 2.0 {
                    continue;
                }
                let area = (std::f32::consts::PI * r * r).max(0.005);
                best_t = t;
                best = Some(AnalyticLightHit {
                    t,
                    radiance: light.color * (light.power / (4.0 * area)).min(35.0),
                    pdf_nee: (t * t) / area,
                    is_delta: false,
                });
            }
        }
    }
    best
}

/// Shadow transmittance from `origin` along `dir` up to `max_dist`:
/// passing through glass/transparent materials per `(1 - opacity)` or transmission.
fn shadow_transmittance(
    scene: &PtScene,
    bvh: &StudioBvh,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> f32 {
    let mut t_remain = max_dist;
    let mut o = origin;
    let mut trans = 1.0f32;
    for _ in 0..8 {
        let Some(hit) = bvh.intersect(scene, o, dir, t_remain) else {
            return trans;
        };
        let mat = &scene.materials[hit.material];
        if mat.emissive && !mat.emissive_fixture_visible {
            let step = hit.t + 1e-3;
            if step >= t_remain {
                return trans;
            }
            t_remain -= step;
            o = hit.point + dir * 1e-3;
            continue;
        }
        let pass = if mat.transmission > 0.01 {
            (mat.transmission * 0.85).max(1.0 - mat.opacity)
        } else if mat.opacity < 0.99 {
            1.0 - mat.opacity
        } else {
            0.0
        };
        if pass <= 0.02 {
            return 0.0;
        }
        trans *= pass;
        if trans < 0.02 {
            return 0.0;
        }
        let step = hit.t + 1e-3;
        if step >= t_remain {
            return trans;
        }
        t_remain -= step;
        o = hit.point + dir * 1e-3;
    }
    trans
}

/// Evaluate normalized LM-63 IES angular intensity for polar angle between `-ldir` and `light_dir`.
#[inline]
fn eval_ies_lut(lut: &[f32; 91], emit_dir: Vec3, light_dir: Vec3) -> f32 {
    let d = light_dir.normalize_or_zero();
    if d.length_squared() < 0.5 {
        return 1.0;
    }
    let cos_t = emit_dir.dot(d).clamp(-1.0, 1.0);
    let theta_deg = cos_t.acos().to_degrees().clamp(0.0, 180.0);
    let f = (theta_deg * 0.5).clamp(0.0, 90.0);
    let i0 = (f.floor() as usize).min(90);
    let i1 = (i0 + 1).min(90);
    let t = f - i0 as f32;
    (lut[i0] * (1.0 - t) + lut[i1] * t).clamp(0.0, 4.0)
}

#[inline]
fn dist_point_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-10 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Apply rounded-edge bevel normal perturbation near dihedral edges (`edge_bevel_mm > 0`).
#[inline]
fn apply_edge_bevel_normal(
    bvh: &StudioBvh,
    hit: &HitInfo,
    n_shad: Vec3,
    edge_bevel_mm: f32,
) -> Vec3 {
    if edge_bevel_mm <= 0.0 || bvh.edge_bevel_neighbors.is_empty() {
        return n_shad;
    }
    let Some(neighbors) = bvh.edge_bevel_neighbors.get(hit.tri_idx) else {
        return n_shad;
    };
    if neighbors.iter().all(|n| n.is_none()) {
        return n_shad;
    }
    let tri = &bvh.tris[hit.tri_idx];
    let v0 = tri.v0;
    let v1 = tri.v0 + tri.e1;
    let v2 = tri.v0 + tri.e2;
    let edges = [(v0, v1), (v1, v2), (v2, v0)];
    let radius = (edge_bevel_mm * 0.001).clamp(0.0005, 0.05);
    let mut accum = Vec3::ZERO;
    for (slot, n_opt) in neighbors.iter().enumerate() {
        let Some(n_adj) = n_opt else {
            continue;
        };
        let adj = if hit.front_face { *n_adj } else { -*n_adj };
        let dist = dist_point_to_segment(hit.point, edges[slot].0, edges[slot].1);
        if dist < radius {
            let t = 1.0 - (dist / radius);
            let w = t * t * (3.0 - 2.0 * t) * 0.48;
            accum += adj * w;
        }
    }
    if accum.length_squared() < 1e-8 {
        return n_shad;
    }
    let blended = (n_shad + accum).normalize_or_zero();
    if blended.dot(hit.geo_normal) > 0.05 {
        blended
    } else {
        n_shad
    }
}

struct LightEvalSample {
    unshadowed: Vec3,
    ldir: Vec3,
    dist: f32,
    cast_shadow: bool,
}

fn eval_artificial_light_sample(
    light: &PtLight,
    origin: Vec3,
    n_shad: Vec3,
    wo: Vec3,
    albedo: Vec3,
    rough: f32,
    metallic: f32,
    mat: &PtMaterial,
    rng: &mut SmallRng,
) -> Option<LightEvalSample> {
    if light.power <= 0.0 {
        return None;
    }
    let (sample_pos, area) = match light.kind {
        PtLightKind::Rect | PtLightKind::Strip => {
            let rx = rng.random_range(-0.5..0.5) * light.width;
            let ry = rng.random_range(-0.5..0.5) * light.height;
            (
                light.position + light.right * rx + light.up * ry,
                (light.width * light.height).max(0.01),
            )
        }
        PtLightKind::Disc => {
            let a = rng.random::<f32>() * std::f32::consts::TAU;
            let rad = light.radius.max(0.03);
            let r = rng.random::<f32>().sqrt() * rad;
            (
                light.position + light.right * (a.cos() * r) + light.up * (a.sin() * r),
                (std::f32::consts::PI * rad * rad).max(0.005),
            )
        }
        PtLightKind::Point | PtLightKind::Spot => {
            let rad = light.radius.clamp(0.03, 0.65);
            (
                light.position + random_in_unit_sphere(rng) * rad,
                (std::f32::consts::PI * rad * rad).max(0.005),
            )
        }
    };
    let to_light = sample_pos - origin;
    let dist2 = to_light.length_squared();
    if dist2 < 1e-5 {
        return None;
    }
    let dist = dist2.sqrt();
    if dist > light.range {
        return None;
    }
    let ldir = to_light / dist;
    let ndotl = n_shad.dot(ldir);
    if ndotl <= 0.0 {
        return None;
    }
    let mut atten = 1.0 / (dist2 + 0.08);
    let r_frac = (dist / light.range.max(0.1)).powi(4);
    atten *= (1.0 - r_frac).max(0.0).powi(2);

    let cos_emit = (-ldir).dot(light.direction);
    match light.kind {
        PtLightKind::Spot => {
            if light.ies_lut.is_none() && cos_emit <= light.outer_cos {
                return None;
            }
            if light.ies_lut.is_none() {
                let t = ((cos_emit - light.outer_cos)
                    / (light.inner_cos - light.outer_cos).max(1e-4))
                .clamp(0.0, 1.0);
                atten *= t * t * (3.0 - 2.0 * t);
            }
        }
        PtLightKind::Rect | PtLightKind::Strip | PtLightKind::Disc => {
            if cos_emit <= 0.0 {
                return None;
            }
            atten *= cos_emit;
        }
        PtLightKind::Point => {}
    }
    if let Some(lut) = &light.ies_lut {
        let ies = eval_ies_lut(lut, -ldir, light.direction);
        if ies <= 1e-5 {
            return None;
        }
        atten *= ies;
    }

    let (brdf, pdf_bsdf) = eval_surface_brdf_and_pdf(
        n_shad,
        wo,
        ldir,
        albedo,
        rough,
        metallic,
        mat.specular,
        mat.specular_tint,
        mat.clearcoat,
    );
    let mis_w = if !light.light_only {
        let pdf_nee = match light.kind {
            PtLightKind::Rect | PtLightKind::Strip | PtLightKind::Disc | PtLightKind::Spot => {
                dist2 / (area * cos_emit.max(1e-4))
            }
            PtLightKind::Point => dist2 / area,
        };
        power_heuristic(pdf_nee, pdf_bsdf)
    } else {
        1.0
    };
    let unshadowed = brdf * light.color * (light.power * ndotl * atten * mis_w);
    Some(LightEvalSample {
        unshadowed,
        ldir,
        dist,
        cast_shadow: light.cast_shadow,
    })
}

#[inline]
fn env_cdf_slice<'a>(scene: &'a PtScene, bvh: &'a StudioBvh) -> Option<&'a [[f32; 3]]> {
    match &scene.env.sky {
        PtSkyMode::Hdri { data, .. } => Some(data.as_slice()),
        PtSkyMode::GeoSky(_) => bvh.geosky_lut.as_ref().map(|g| g.data.as_slice()),
        PtSkyMode::SolidColor(_) => None,
    }
}

#[inline]
fn eval_portal_pdf(bvh: &StudioBvh, origin: Vec3, dir: Vec3) -> f32 {
    if bvh.portal_tris.is_empty() || bvh.portal_total_area <= 0.0 {
        return 0.0;
    }
    let mut pdf_sum = 0.0f32;
    for &ti in &bvh.portal_tris {
        let tri = &bvh.tris[ti as usize];
        let h = dir.cross(tri.e2);
        let a = tri.e1.dot(h);
        if a.abs() < 1e-8 {
            continue;
        }
        let f = 1.0 / a;
        let s = origin - tri.v0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(tri.e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * tri.e2.dot(q);
        if t > 1e-3 {
            let cos_p = dir.dot(tri.geo_n).abs().max(1e-4);
            pdf_sum += (t * t) / (bvh.portal_total_area * cos_p);
        }
    }
    pdf_sum
}

#[inline]
fn clamp_bounce_contrib(v: Vec3, depth: u32) -> Vec3 {
    let limit = if depth == 0 { 30.0 } else { 8.0 };
    let m = v.max_element();
    if m > limit {
        v * (limit / m)
    } else {
        v
    }
}

/// Direct lighting (Next-Event Estimation): Sun + GeoSky/HDRI/Portal CDF (with MIS) +
/// Artificial Lights (direct loop for <=4 lights, M=4 power-weighted RIS for >4) +
/// 1 emissive-triangle sample from the CDF.
fn sample_direct_lighting(
    scene: &PtScene,
    bvh: &StudioBvh,
    hit: &HitInfo,
    n_shad: Vec3,
    wo: Vec3,
    albedo: Vec3,
    rough: f32,
    metallic: f32,
    mat: &PtMaterial,
    rng: &mut SmallRng,
) -> Vec3 {
    let mut direct = Vec3::ZERO;
    let origin = hit.point + hit.geo_normal * 1e-3;

    // 1. Directional Sun (soft angular disk ~0.5 deg)
    if let Some(sun_dir) = scene.env.sun_dir {
        if scene.env.sun_strength > 0.0 {
            let ang_r = scene.env.sun_angular_radius.clamp(0.002, 0.25);
            let jittered = (sun_dir + random_in_unit_sphere(rng) * ang_r).normalize();
            let ndotl = n_shad.dot(jittered);
            if ndotl > 0.0 {
                let vis = shadow_transmittance(scene, bvh, origin, jittered, 1e4);
                if vis > 0.0 {
                    let (brdf, _) = eval_surface_brdf_and_pdf(
                        n_shad,
                        wo,
                        jittered,
                        albedo,
                        rough,
                        metallic,
                        mat.specular,
                        mat.specular_tint,
                        mat.clearcoat,
                    );
                    direct += brdf * scene.env.sun_color * (scene.env.sun_strength * ndotl * vis);
                }
            }
        }
    }

    // 1b. Importance-sampled Environment (HDRI & GeoSky) + Window Portal NEE + MIS
    if let (Some(cdf), Some(env_data)) = (&bvh.hdri_cdf, env_cdf_slice(scene, bvh)) {
        let has_portals = !bvh.portal_tris.is_empty() && bvh.portal_total_area > 0.0;
        let use_portal = has_portals && rng.random::<f32>() < 0.5;
        let sample_res: Option<(Vec3, f32)> = if use_portal {
            let pick = rng.random::<f32>();
            let pi = bvh
                .portal_cdf
                .partition_point(|c| *c < pick)
                .min(bvh.portal_tris.len() - 1);
            let ptri = &bvh.tris[bvh.portal_tris[pi] as usize];
            let su = rng.random::<f32>().sqrt();
            let b0 = 1.0 - su;
            let b1 = rng.random::<f32>() * su;
            let _ = b0;
            let b2 = su * (1.0 - b1 / su.max(1e-6));
            let b1_tri = b1;
            let b2_tri = (1.0 - b0 - b1_tri).max(0.0);
            let _ = b2;
            let ppos = ptri.v0 + ptri.e1 * b1_tri + ptri.e2 * b2_tri;
            let to_p = ppos - origin;
            let dist2 = to_p.length_squared();
            if dist2 > 1e-4 {
                let wi = to_p / dist2.sqrt();
                let cos_p = wi.dot(ptri.geo_n).abs().max(1e-4);
                let pdf_portal = eval_portal_pdf(bvh, origin, wi)
                    .max(dist2 / (bvh.portal_total_area * cos_p));
                let pdf_env = cdf.pdf(wi, env_data);
                let pdf_comb = 0.5 * pdf_env + 0.5 * pdf_portal;
                Some((wi, pdf_comb))
            } else {
                None
            }
        } else {
            let (wi, pdf_env) = cdf.sample(
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
                rng.random::<f32>(),
                env_data,
            );
            let pdf_comb = if has_portals {
                0.5 * pdf_env + 0.5 * eval_portal_pdf(bvh, origin, wi)
            } else {
                pdf_env
            };
            Some((wi, pdf_comb))
        };
        if let Some((wi, pdf_env)) = sample_res {
            let ndotl = n_shad.dot(wi);
            if ndotl > 1e-4 && pdf_env > 1e-6 {
                let vis = shadow_transmittance(scene, bvh, origin, wi, 1e4);
                if vis > 0.0 {
                    let sky = eval_sky(wi, &scene.env);
                    let (brdf, pdf_bsdf) = eval_surface_brdf_and_pdf(
                        n_shad,
                        wo,
                        wi,
                        albedo,
                        rough,
                        metallic,
                        mat.specular,
                        mat.specular_tint,
                        mat.clearcoat,
                    );
                    let mis_w = power_heuristic(pdf_env, pdf_bsdf);
                    let contrib = brdf * sky * (ndotl * vis * mis_w / pdf_env);
                    direct += contrib.min(Vec3::splat(25.0));
                }
            }
        }
    }

    // 2. Artificial lights: exact loop when <= 4 lights; M=4 power-weighted RIS when > 4 lights
    if scene.lights.len() <= 4 {
        for light in &scene.lights {
            let Some(s) = eval_artificial_light_sample(
                light, origin, n_shad, wo, albedo, rough, metallic, mat, rng,
            ) else {
                continue;
            };
            let vis = if s.cast_shadow {
                shadow_transmittance(scene, bvh, origin, s.ldir, (s.dist - 2e-3).max(1e-3))
            } else {
                1.0
            };
            if vis > 0.0 {
                direct += s.unshadowed * vis;
            }
        }
    } else if bvh.light_total_weight > 0.0 {
        const RIS_CANDIDATES: usize = 4;
        let mut w_sum = 0.0f32;
        let mut selected: Option<(LightEvalSample, f32)> = None;
        for _ in 0..RIS_CANDIDATES {
            let pick = rng.random::<f32>();
            let li = bvh
                .light_cdf
                .partition_point(|c| *c < pick)
                .min(scene.lights.len() - 1);
            let p_src = (bvh.light_weights[li] / bvh.light_total_weight).max(1e-6);
            if let Some(cand) = eval_artificial_light_sample(
                &scene.lights[li],
                origin,
                n_shad,
                wo,
                albedo,
                rough,
                metallic,
                mat,
                rng,
            ) {
                let p_hat = (0.2126 * cand.unshadowed.x
                    + 0.7152 * cand.unshadowed.y
                    + 0.0722 * cand.unshadowed.z)
                    .max(0.0);
                if p_hat > 1e-6 {
                    let w_k = p_hat / p_src;
                    w_sum += w_k;
                    if rng.random::<f32>() * w_sum <= w_k {
                        selected = Some((cand, p_hat));
                    }
                }
            }
        }
        if let Some((sel, p_hat)) = selected {
            let ris_scale = (w_sum / RIS_CANDIDATES as f32) / p_hat.max(1e-6);
            let vis = if sel.cast_shadow {
                shadow_transmittance(scene, bvh, origin, sel.ldir, (sel.dist - 2e-3).max(1e-3))
            } else {
                1.0
            };
            if vis > 0.0 {
                direct += (sel.unshadowed * (ris_scale * vis)).min(Vec3::splat(35.0));
            }
        }
    }

    // 3. Explicit Emissive Triangle Sampling (neon signs / TV screens) with MIS
    if !bvh.emissives.is_empty() && bvh.emissive_total_weight > 0.0 {
        let pick = rng.random::<f32>();
        let idx = bvh
            .emissives
            .partition_point(|e| e.cdf < pick)
            .min(bvh.emissives.len() - 1);
        let entry = bvh.emissives[idx];
        let etri = &bvh.tris[entry.tri_idx];
        let su = rng.random::<f32>().sqrt();
        let b0 = 1.0 - su;
        let b1 = rng.random::<f32>() * su;
        let b2 = 1.0 - b0 - b1;
        let epos = etri.v0 + etri.e1 * b1 + etri.e2 * b2;
        let to_e = epos - origin;
        let dist2 = to_e.length_squared();
        if dist2 > 1e-4 {
            let dist = dist2.sqrt();
            let ldir = to_e / dist;
            let ndotl = n_shad.dot(ldir);
            let cos_emit = etri.geo_n.dot(-ldir).abs();
            if ndotl > 0.0 && cos_emit > 1e-3 {
                let vis = shadow_transmittance(scene, bvh, origin, ldir, (dist - 3e-3).max(1e-3));
                if vis > 0.0 {
                    let emat = &scene.materials[etri.material];
                    let raw_euv = etri.uv0 * b0 + etri.uv1 * b1 + etri.uv2 * b2;
                    let euv = apply_uv_transform(emat, raw_euv);
                    let emit_rgb = if emat.base_tex.is_some() {
                        sample_base_rgba(emat, euv, &scene.textures).0
                    } else {
                        emat.emissive_color
                    };
                    let emission = emit_rgb * (emat.emissive_intensity * 0.65);
                    let pdf_area = (entry.weight / bvh.emissive_total_weight) / etri.area.max(1e-6);
                    let pdf_omega = (pdf_area * dist2 / cos_emit.max(1e-4)).max(1e-5);
                    let (brdf, pdf_bsdf) = eval_surface_brdf_and_pdf(
                        n_shad,
                        wo,
                        ldir,
                        albedo,
                        rough,
                        metallic,
                        mat.specular,
                        mat.specular_tint,
                        mat.clearcoat,
                    );
                    let mis_w = if emat.emissive_fixture_visible {
                        power_heuristic(pdf_omega, pdf_bsdf)
                    } else {
                        1.0
                    };
                    let geom = (ndotl * cos_emit) / (dist2 + 0.04);
                    let contrib = brdf * emission * (geom * vis * mis_w / pdf_area.max(1e-5));
                    direct += contrib.min(Vec3::splat(8.0));
                }
            }
        }
    }

    direct
}

/// Direct unoccluded vs shadowed ratio for shadow-catcher ground planes under `transparent_bg`.
fn ground_shadow_opacity(
    scene: &PtScene,
    bvh: &StudioBvh,
    hit: &HitInfo,
    n_shad: Vec3,
    rng: &mut SmallRng,
) -> f32 {
    let origin = hit.point + hit.geo_normal * 1e-3;
    let mut unshadowed = 0.0f32;
    let mut lit = 0.0f32;
    if let Some(sun_dir) = scene.env.sun_dir {
        if scene.env.sun_strength > 0.0 {
            let ang_r = scene.env.sun_angular_radius.clamp(0.002, 0.25);
            let jittered = (sun_dir + random_in_unit_sphere(rng) * ang_r).normalize();
            let ndotl = n_shad.dot(jittered).max(0.0);
            if ndotl > 0.0 {
                let w = scene.env.sun_strength * ndotl;
                let vis = shadow_transmittance(scene, bvh, origin, jittered, 1e4);
                unshadowed += w;
                lit += w * vis;
            }
        }
    }
    for light in &scene.lights {
        if light.power <= 0.0 {
            continue;
        }
        let sample_pos = match light.kind {
            PtLightKind::Rect | PtLightKind::Strip => {
                light.position
                    + light.right * (rng.random_range(-0.5..0.5) * light.width)
                    + light.up * (rng.random_range(-0.5..0.5) * light.height)
            }
            PtLightKind::Disc => {
                let a = rng.random::<f32>() * std::f32::consts::TAU;
                let r = rng.random::<f32>().sqrt() * light.radius.max(0.03);
                light.position + light.right * (a.cos() * r) + light.up * (a.sin() * r)
            }
            PtLightKind::Point | PtLightKind::Spot => {
                light.position + random_in_unit_sphere(rng) * light.radius.clamp(0.03, 0.65)
            }
        };
        let to_l = sample_pos - origin;
        let dist2 = to_l.length_squared();
        if dist2 < 1e-5 {
            continue;
        }
        let dist = dist2.sqrt();
        if dist > light.range {
            continue;
        }
        let ldir = to_l / dist;
        let ndotl = n_shad.dot(ldir).max(0.0);
        if ndotl <= 0.0 {
            continue;
        }
        let mut atten = 1.0 / (dist2 + 0.08);
        let r_frac = (dist / light.range.max(0.1)).powi(4);
        atten *= (1.0 - r_frac).max(0.0).powi(2);
        match light.kind {
            PtLightKind::Spot => {
                let c = (-ldir).dot(light.direction);
                if c <= light.outer_cos {
                    continue;
                }
                let t = ((c - light.outer_cos) / (light.inner_cos - light.outer_cos).max(1e-4)).clamp(0.0, 1.0);
                atten *= t * t * (3.0 - 2.0 * t);
            }
            PtLightKind::Rect | PtLightKind::Strip | PtLightKind::Disc => {
                let c = (-ldir).dot(light.direction);
                if c <= 0.0 {
                    continue;
                }
                atten *= c;
            }
            _ => {}
        }
        let w = light.power * ndotl * atten;
        let vis = if light.cast_shadow {
            shadow_transmittance(scene, bvh, origin, ldir, (dist - 2e-3).max(1e-3))
        } else {
            1.0
        };
        unshadowed += w;
        lit += w * vis;
    }
    if unshadowed <= 1e-5 {
        return 0.0;
    }
    (1.0 - (lit / unshadowed)).clamp(0.0, 0.85)
}

fn trace_path(
    scene: &PtScene,
    bvh: &StudioBvh,
    mut origin: Vec3,
    mut dir: Vec3,
    rng: &mut SmallRng,
    max_depth: u32,
) -> ([f32; 4], Vec3, Vec3) {
    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;
    let mut alpha = 1.0f32;
    let mut first_albedo = Vec3::ZERO;
    let mut first_normal = Vec3::ZERO;
    let mut recorded_aov = false;
    let mut prev_specular = true;
    let mut prev_bsdf_pdf = 1e6f32;
    let mut depth = 0u32;
    let mut transparent_steps = 0u32;
    let mut primary_hit_t: Option<f32> = None;
    let cam_origin = origin;
    let cam_dir = dir;

    while depth < max_depth {
        let geom_hit = bvh.intersect(scene, origin, dir, 1e5);
        let max_light_t = geom_hit.as_ref().map(|h| h.t).unwrap_or(1e5);
        if let Some(lh) = intersect_analytic_lights(scene, origin, dir, max_light_t) {
            if !recorded_aov {
                first_albedo = Vec3::ONE;
                first_normal = -dir;
                if depth == 0 {
                    primary_hit_t = Some(lh.t);
                }
            }
            let mis_w = if depth == 0 || prev_specular || lh.is_delta {
                1.0
            } else {
                power_heuristic(prev_bsdf_pdf, lh.pdf_nee)
            };
            radiance += clamp_bounce_contrib(throughput * lh.radiance * mis_w, depth);
            break;
        }

        let Some(hit) = geom_hit else {
            if depth == 0 && scene.env.transparent_bg {
                alpha = 0.0;
            } else {
                let sky_mis = if depth > 0 && !prev_specular {
                    if let (Some(cdf), Some(env_data)) = (&bvh.hdri_cdf, env_cdf_slice(scene, bvh)) {
                        let pdf_env = cdf.pdf(dir, env_data);
                        let pdf_nee = if !bvh.portal_tris.is_empty() && bvh.portal_total_area > 0.0 {
                            0.5 * pdf_env + 0.5 * eval_portal_pdf(bvh, origin, dir)
                        } else {
                            pdf_env
                        };
                        power_heuristic(prev_bsdf_pdf, pdf_nee)
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };
                radiance += clamp_bounce_contrib(throughput * eval_sky(dir, &scene.env) * sky_mis, depth);
            }
            break;
        };

        let mat = &scene.materials[hit.material];
        let (base_tex_rgb, _tex_a) = sample_base_rgba(mat, hit.uv, &scene.textures);
        let base_rgb = (base_tex_rgb * hit.vcol).clamp(Vec3::ZERO, Vec3::ONE);
        let n_shad_raw = sample_shading_normal(mat, &hit, &scene.textures);
        let n_shad = apply_edge_bevel_normal(bvh, &hit, n_shad_raw, mat.edge_bevel_mm);
        let (rough, metallic, ao) = sample_metal_rough_ao(mat, hit.uv, &scene.textures);

        // Shadow-catcher Ground plane when transparent_bg is enabled
        if depth == 0 && mat.is_ground && scene.env.transparent_bg {
            alpha = ground_shadow_opacity(scene, bvh, &hit, n_shad, rng);
            radiance = Vec3::ZERO;
            first_albedo = Vec3::ZERO;
            first_normal = n_shad;
            break;
        }

        // Unlit screen (Multimedia)
        if mat.unlit {
            if !recorded_aov {
                first_albedo = base_rgb;
                first_normal = n_shad;
                primary_hit_t = Some(hit.t);
            }
            radiance += throughput * base_rgb;
            break;
        }

        // Emissive surface
        if mat.emissive && mat.emissive_intensity > 0.0 {
            if depth == 0 && !mat.emissive_fixture_visible && transparent_steps < 8 {
                origin = hit.point + dir * 1e-3;
                transparent_steps += 1;
                continue;
            }
            if !recorded_aov {
                first_albedo = base_rgb;
                first_normal = n_shad;
                primary_hit_t = Some(hit.t);
            }
            let mis_w = if depth == 0 || prev_specular || bvh.emissives.is_empty() {
                1.0
            } else {
                let lum = (0.2126 * mat.emissive_color.x
                    + 0.7152 * mat.emissive_color.y
                    + 0.0722 * mat.emissive_color.z)
                    .max(0.05);
                let pdf_area = (mat.emissive_intensity * lum) / bvh.emissive_total_weight.max(1e-6);
                let cos_emit = hit.geo_normal.dot(-dir).abs().max(1e-4);
                let pdf_omega = (pdf_area * hit.t * hit.t / cos_emit).max(1e-5);
                power_heuristic(prev_bsdf_pdf, pdf_omega)
            };
            let emit_rgb = if mat.base_tex.is_some() {
                base_rgb
            } else {
                mat.emissive_color
            };
            radiance += clamp_bounce_contrib(
                throughput * emit_rgb * (mat.emissive_intensity * 0.65 * mis_w),
                depth,
            );
            break;
        }

        // Stochastic alpha transparency
        if mat.transmission <= 0.01 && mat.opacity < 0.99 && transparent_steps < 8 {
            if rng.random::<f32>() > mat.opacity {
                origin = hit.point + dir * 1e-3;
                transparent_steps += 1;
                continue;
            }
        }

        if primary_hit_t.is_none() {
            primary_hit_t = Some(hit.t);
        }

        let wo = (-dir).normalize();
        let cos_v = wo.dot(n_shad).clamp(1e-4, 1.0);

        // 1. Glass / Dielectric Transmission (Thin-walled architectural pane OR Solid Beer-Lambert volume)
        if mat.transmission > 0.05 {
            let ior = mat.ior.max(1.01);
            let f0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
            let alpha_g = (rough * rough).max(0.002);
            let h = if alpha_g > 0.01 {
                sample_ggx_vndf(n_shad, wo, alpha_g, rng.random(), rng.random())
            } else {
                n_shad
            };
            let cos_vh = wo.dot(h).clamp(0.0, 1.0);
            let fresnel = schlick(cos_vh, f0);
            if mat.thin_walled {
                let r_thin = (fresnel
                    + (1.0 - fresnel) * (1.0 - fresnel) * fresnel
                        / (1.0 - fresnel * fresnel).max(1e-4))
                .clamp(0.02, 0.98);
                if rng.random::<f32>() < r_thin {
                    let next_d = reflect(dir, h).normalize();
                    if next_d.dot(hit.geo_normal) <= 0.0 {
                        break;
                    }
                    origin = hit.point + hit.geo_normal * 1e-3;
                    dir = next_d;
                } else {
                    throughput *= Vec3::ONE.lerp(base_rgb, 0.15);
                    let next_d = if rough > 0.05 {
                        (dir + (h - n_shad) * (rough * 0.35)).normalize_or_zero()
                    } else {
                        dir
                    };
                    origin = hit.point + next_d * 2e-3;
                    dir = next_d;
                }
                prev_specular = rough < 0.08;
                prev_bsdf_pdf = 1e6;
                depth += 1;
                continue;
            }
            if !hit.front_face {
                let sigma_a = (Vec3::ONE - base_rgb.clamp(Vec3::splat(0.02), Vec3::ONE))
                    * (1.25 * mat.transmission);
                throughput *= (-sigma_a * hit.t).exp();
            }
            let eta = if hit.front_face { 1.0 / ior } else { ior };
            if rng.random::<f32>() < fresnel {
                let next_d = reflect(dir, h).normalize();
                if next_d.dot(hit.geo_normal) <= 0.0 {
                    break;
                }
                origin = hit.point + hit.geo_normal * 1e-3;
                dir = next_d;
            } else if let Some(refr) = refract(dir, h, eta) {
                if hit.front_face {
                    throughput *= Vec3::ONE.lerp(base_rgb, 0.15);
                }
                origin = hit.point - hit.geo_normal * 1e-3;
                dir = refr;
            } else {
                origin = hit.point + hit.geo_normal * 1e-3;
                dir = reflect(dir, h).normalize();
            }
            prev_specular = true;
            prev_bsdf_pdf = 1e6;
            depth += 1;
            continue;
        }

        // Record diffuse/rough AOV (defer across smooth mirrors `rough < 0.08`)
        let is_pure_mirror = rough < 0.08 && (metallic > 0.65 || mat.clearcoat > 0.6);
        if !recorded_aov && !is_pure_mirror {
            first_albedo = base_rgb;
            first_normal = n_shad;
            recorded_aov = true;
        }

        // Direct lighting (diffuse + GGX specular + clearcoat)
        let direct = sample_direct_lighting(
            scene,
            bvh,
            &hit,
            n_shad,
            wo,
            base_rgb,
            rough,
            metallic,
            mat,
            rng,
        );
        radiance += clamp_bounce_contrib(throughput * direct, depth);
        let bounce_ao = if depth > 0 { ao } else { 1.0 };

        // Pick next BSDF bounce lobe: Clearcoat vs GGX VNDF Specular vs Cosine Diffuse
        let dielectric_f0 = (0.08 * mat.specular).clamp(0.01, 0.16);
        let coat_prob = if mat.clearcoat > 0.05 {
            (schlick(cos_v, 0.04) * mat.clearcoat).clamp(0.0, 0.9)
        } else {
            0.0
        };
        let spec_prob = (metallic + (1.0 - metallic) * schlick(cos_v, dielectric_f0)).clamp(0.05, 0.98);
        let u_bsdf = rng.random::<f32>();

        if u_bsdf < coat_prob {
            let h = sample_ggx_vndf(n_shad, wo, 0.025, rng.random(), rng.random());
            let next_d = reflect(dir, h).normalize();
            let ndotl = n_shad.dot(next_d);
            if ndotl <= 0.0 || next_d.dot(hit.geo_normal) <= 0.0 {
                break;
            }
            let vdoth = wo.dot(h).clamp(0.0, 1.0);
            let f_coat = schlick(vdoth, 0.04) * mat.clearcoat;
            let g2 = smith_g2_ggx(ndotl, cos_v, 0.025);
            let g1v = smith_g1_ggx(cos_v, 0.025).max(1e-4);
            let weight = (f_coat * g2 / (g1v * coat_prob)).clamp(0.0, 2.0);
            throughput *= weight * bounce_ao;
            origin = hit.point + hit.geo_normal * 1e-3;
            dir = next_d;
            let d = ggx_d(n_shad.dot(h).max(0.0), 0.025);
            prev_bsdf_pdf = (d * g1v / (4.0 * cos_v)).max(1e-5) * coat_prob;
            prev_specular = true;
        } else if u_bsdf < coat_prob + (1.0 - coat_prob) * spec_prob {
            let lobe_prob = ((1.0 - coat_prob) * spec_prob).max(1e-4);
            let alpha = (rough * rough).max(0.004);
            let h = sample_ggx_vndf(n_shad, wo, alpha, rng.random(), rng.random());
            let next_d = reflect(dir, h).normalize();
            let ndotl = n_shad.dot(next_d);
            if ndotl <= 0.0 || next_d.dot(hit.geo_normal) <= 0.0 {
                break;
            }
            let vdoth = wo.dot(h).clamp(0.0, 1.0);
            let f0 = Vec3::splat(dielectric_f0) * mat.specular_tint;
            let f0_mix = f0.lerp(base_rgb, metallic);
            let f_spec = schlick_vec3(vdoth, f0_mix);
            let g2 = smith_g2_ggx(ndotl, cos_v, alpha);
            let g1v = smith_g1_ggx(cos_v, alpha).max(1e-4);
            let coat_att = if mat.clearcoat > 0.05 {
                1.0 - schlick(cos_v, 0.04) * mat.clearcoat
            } else {
                1.0
            };
            let spec_weight = (f_spec * (g2 / g1v) * coat_att / lobe_prob)
                .clamp(Vec3::ZERO, Vec3::splat(4.0));
            throughput *= spec_weight * bounce_ao;
            origin = hit.point + hit.geo_normal * 1e-3;
            dir = next_d;
            let d = ggx_d(n_shad.dot(h).max(0.0), alpha);
            prev_bsdf_pdf = (d * g1v / (4.0 * cos_v)).max(1e-5) * lobe_prob;
            prev_specular = rough < 0.08;
        } else {
            let lobe_prob = ((1.0 - coat_prob) * (1.0 - spec_prob)).max(1e-4);
            let next_d = cosine_hemisphere(n_shad, rng);
            if next_d.dot(hit.geo_normal) <= 0.0 {
                break;
            }
            let f0 = Vec3::splat(dielectric_f0) * mat.specular_tint;
            let f_spec = schlick_vec3(cos_v, f0.lerp(base_rgb, metallic));
            let coat_att = if mat.clearcoat > 0.05 {
                1.0 - schlick(cos_v, 0.04) * mat.clearcoat
            } else {
                1.0
            };
            let diff_weight = ((Vec3::ONE - f_spec) * (1.0 - metallic) * coat_att * base_rgb
                / lobe_prob)
                .clamp(Vec3::ZERO, Vec3::splat(4.0));
            throughput *= diff_weight * bounce_ao;
            origin = hit.point + hit.geo_normal * 1e-3;
            dir = next_d;
            prev_bsdf_pdf = (n_shad.dot(next_d).max(0.0) * std::f32::consts::FRAC_1_PI * lobe_prob).max(1e-5);
            prev_specular = false;
        }

        if !recorded_aov && depth + 1 >= max_depth {
            first_albedo = base_rgb;
            first_normal = n_shad;
            recorded_aov = true;
        }

        depth += 1;
        if depth >= 3 {
            let p = throughput.max_element().clamp(0.05, 0.95);
            if rng.random::<f32>() > p {
                break;
            }
            throughput /= p;
        }
    }

    if scene.env.fog_enabled && scene.env.fog_density > 0.0 && alpha > 0.0 {
        if let Some(d) = primary_hit_t {
            let falloff = scene.env.fog_height_falloff.max(0.0);
            let tau = if falloff > 1e-4 {
                let h0 = (cam_origin.y - scene.env.fog_base_height).max(-50.0);
                let base_d = scene.env.fog_density * (-falloff * h0).clamp(-30.0, 8.0).exp();
                let dy = cam_dir.y;
                if (falloff * dy * d).abs() > 1e-3 {
                    let k = falloff * dy;
                    base_d * ((1.0 - (-k * d).exp()) / k).max(0.0)
                } else {
                    base_d * d
                }
            } else {
                scene.env.fog_density * d
            };
            let tr = (-tau).exp().clamp(0.0, 1.0);
            let mut fog_inscatter = scene.env.fog_color * scene.env.sky_scale * scene.env.env_intensity;
            if let Some(sun_dir) = scene.env.sun_dir {
                let g = scene.env.fog_mie_g.clamp(-0.9, 0.9);
                let cos_t = cam_dir.dot(sun_dir);
                let denom = (1.0 + g * g - 2.0 * g * cos_t).max(1e-3);
                let hg = (1.0 - g * g) / (4.0 * std::f32::consts::PI * denom * denom.sqrt());
                fog_inscatter += scene.env.sun_color * (scene.env.sun_strength * hg * 0.12);
            }
            radiance = radiance * tr + fog_inscatter * (1.0 - tr);
        }
    }

    // Clamp extreme fireflies in base-EV14 space, then apply exposure compensation
    let gain = scene.env.exposure_gain.max(0.0);
    let r = if radiance.x.is_finite() { radiance.x.clamp(0.0, 30.0) * gain } else { 0.0 };
    let g = if radiance.y.is_finite() { radiance.y.clamp(0.0, 30.0) * gain } else { 0.0 };
    let b = if radiance.z.is_finite() { radiance.z.clamp(0.0, 30.0) * gain } else { 0.0 };
    let aov_alb = first_albedo.clamp(Vec3::ZERO, Vec3::ONE);
    let aov_nrm = if first_normal.length_squared() > 1e-6 {
        first_normal.normalize().clamp(Vec3::NEG_ONE, Vec3::ONE)
    } else {
        Vec3::ZERO
    };
    ([r, g, b, alpha], aov_alb, aov_nrm)
}

/// Progressive Studio Path Tracer rendering (GPU compute when available, with automatic CPU fallback).
/// Calls `on_progress(spp_done, target_spp, &current_rgba_linear)` after
/// each chunk finishes so the viewer can show a live preview.
/// Stops cleanly when `cancel` is set (returns `None`), or immediately
/// finishes up and returns the interim result when `finish_early` is set.
pub fn render_studio_progressive<F>(
    scene: &PtScene,
    camera: &PtCamera,
    config: &StudioRenderConfig,
    cancel: &AtomicBool,
    finish_early: &AtomicBool,
    mut on_progress: F,
) -> Option<StudioOutput>
where
    F: FnMut(u32, u32, &[[f32; 4]]),
{
    let (scene_key, bvh) = get_or_build_bvh(scene);
    if cancel.load(Ordering::Relaxed) {
        return None;
    }

    #[cfg(feature = "gpu")]
    {
        let force_cpu = std::env::var("ARUNIKA_PT_BACKEND")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);
        if !force_cpu {
            match crate::gpu::try_render_studio_gpu(
                scene,
                scene_key,
                &bvh,
                camera,
                config,
                cancel,
                finish_early,
                &mut on_progress,
            ) {
                Ok(res) => return res,
                Err(reason) => {
                    eprintln!("[arunika-pathtracer] GPU fallback to CPU: {reason}");
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                }
            }
        }
    }

    render_studio_progressive_cpu_with_bvh(
        scene,
        &bvh,
        camera,
        config,
        cancel,
        finish_early,
        on_progress,
    )
}

/// CPU-only Progressive Studio Path Tracer entrypoint.
pub fn render_studio_progressive_cpu<F>(
    scene: &PtScene,
    camera: &PtCamera,
    config: &StudioRenderConfig,
    cancel: &AtomicBool,
    finish_early: &AtomicBool,
    on_progress: F,
) -> Option<StudioOutput>
where
    F: FnMut(u32, u32, &[[f32; 4]]),
{
    let (_scene_key, bvh) = get_or_build_bvh(scene);
    render_studio_progressive_cpu_with_bvh(
        scene,
        &bvh,
        camera,
        config,
        cancel,
        finish_early,
        on_progress,
    )
}

fn render_studio_progressive_cpu_with_bvh<F>(
    scene: &PtScene,
    bvh: &StudioBvh,
    camera: &PtCamera,
    config: &StudioRenderConfig,
    cancel: &AtomicBool,
    finish_early: &AtomicBool,
    mut on_progress: F,
) -> Option<StudioOutput>
where
    F: FnMut(u32, u32, &[[f32; 4]]),
{
    let w = config.width.max(1);
    let h = config.height.max(1);
    let target_spp = config.target_spp.max(1);
    let chunk_spp = config.chunk_spp.max(1);

    if cancel.load(Ordering::Relaxed) {
        return None;
    }

    let n_px = (w as usize) * (h as usize);
    let mut sum_rgba = vec![[0.0f32; 4]; n_px];
    let mut sum_albedo = vec![[0.0f32; 3]; n_px];
    let mut sum_normal = vec![[0.0f32; 3]; n_px];
    let mut preview_rgba = vec![[0.0f32; 4]; n_px];
    let mut px_spp = vec![0u32; n_px];
    let mut lum_mean = vec![0.0f32; n_px];
    let mut lum_m2 = vec![0.0f32; n_px];
    let mut converged = vec![false; n_px];
    let mut spp_done = 0u32;
    let mut total_samples_traced = 0u64;
    let min_adaptive_spp = config.adaptive_min_spp.max(4);
    let noise_thresh = config.adaptive_noise_threshold.clamp(0.002, 0.25);

    while spp_done < target_spp {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        if spp_done > 0 && finish_early.load(Ordering::Relaxed) {
            break;
        }
        let batch = chunk_spp.min(target_spp - spp_done);
        let start_s = spp_done;
        let use_adaptive = config.adaptive_sampling;

        type PxBatch = Option<([f32; 4], [f32; 3], [f32; 3], f32, f32, u32)>;
        let row_results: Vec<Vec<PxBatch>> = (0..h)
            .into_par_iter()
            .map(|y| {
                let mut row = Vec::with_capacity(w as usize);
                if cancel.load(Ordering::Relaxed) {
                    row.resize(w as usize, None);
                    return row;
                }
                let base = y as usize * w as usize;
                for x in 0..w {
                    let i = base + x as usize;
                    if use_adaptive && converged[i] {
                        row.push(None);
                        continue;
                    }
                    let mut acc = [0.0f32; 4];
                    let mut alb = Vec3::ZERO;
                    let mut nrm = Vec3::ZERO;
                    let mut mean = lum_mean[i];
                    let mut m2 = lum_m2[i];
                    let mut n = px_spp[i];
                    for k in 0..batch {
                        let s = start_s + k;
                        let seed = ((y as u64 * w as u64 + x as u64).wrapping_mul(0x9E3779B97F4A7C15))
                            .wrapping_add((s as u64).wrapping_mul(0xBF58476D1CE4E5B9))
                            .wrapping_add(0x94D049BB133111EB);
                        let mut rng = SmallRng::seed_from_u64(seed);
                        let u = (x as f32 + rng.random::<f32>()) / w as f32;
                        let v = 1.0 - (y as f32 + rng.random::<f32>()) / h as f32;
                        let (orig, dir) = camera.ray_sample(u, v, rng.random(), rng.random());
                        let (c, a, n_aov) =
                            trace_path(scene, bvh, orig, dir, &mut rng, config.max_depth);
                        for ch in 0..4 {
                            acc[ch] += c[ch];
                        }
                        alb += a;
                        nrm += n_aov;
                        let lum = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0);
                        n += 1;
                        let delta = lum - mean;
                        mean += delta / n as f32;
                        m2 += delta * (lum - mean);
                    }
                    row.push(Some((acc, alb.to_array(), nrm.to_array(), mean, m2, n)));
                }
                row
            })
            .collect();

        if cancel.load(Ordering::Relaxed) {
            return None;
        }

        spp_done += batch;
        let mut all_converged = use_adaptive;
        for (y, row) in row_results.iter().enumerate() {
            let base = y * w as usize;
            for (x, px_opt) in row.iter().enumerate() {
                let i = base + x;
                if let Some(&(c, a, n_aov, mean, m2, n)) = px_opt.as_ref() {
                    let added = n.saturating_sub(px_spp[i]) as u64;
                    total_samples_traced += added;
                    px_spp[i] = n;
                    lum_mean[i] = mean;
                    lum_m2[i] = m2;
                    let inv = 1.0 / n.max(1) as f32;
                    for ch in 0..4 {
                        sum_rgba[i][ch] += c[ch];
                        preview_rgba[i][ch] = sum_rgba[i][ch] * inv;
                    }
                    for ch in 0..3 {
                        sum_albedo[i][ch] += a[ch];
                        sum_normal[i][ch] += n_aov[ch];
                    }
                    if use_adaptive && n >= min_adaptive_spp && n > 1 {
                        let var = (m2 / (n - 1) as f32).max(0.0);
                        let se = (var / n as f32).sqrt();
                        let rel_se = se / mean.max(0.05);
                        if rel_se < noise_thresh {
                            converged[i] = true;
                        }
                    }
                }
                if use_adaptive && !converged[i] {
                    all_converged = false;
                }
            }
        }
        on_progress(spp_done, target_spp, &preview_rgba);
        if all_converged {
            break;
        }
    }

    let converged_pixels = converged.iter().filter(|&&c| c).count() as u32;
    let albedo = sum_albedo
        .into_iter()
        .enumerate()
        .map(|(i, a)| {
            let inv = 1.0 / px_spp[i].max(1) as f32;
            [a[0] * inv, a[1] * inv, a[2] * inv]
        })
        .collect();
    let normal = sum_normal
        .into_iter()
        .map(|n| {
            let v = Vec3::new(n[0], n[1], n[2]).normalize_or_zero();
            [v.x, v.y, v.z]
        })
        .collect();

    Some(StudioOutput {
        width: w,
        height: h,
        spp_done,
        total_samples_traced,
        converged_pixels,
        rgba_linear: preview_rgba,
        albedo,
        normal,
        backend_used: "CPU",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_room_scene() -> PtScene {
        let floor_mat = PtMaterial {
            albedo: Vec3::splat(0.6),
            roughness: 0.8,
            ..Default::default()
        };
        let neon_mat = PtMaterial {
            albedo: Vec3::new(1.0, 0.2, 0.7),
            emissive: true,
            emissive_color: Vec3::new(1.0, 0.2, 0.7),
            emissive_intensity: 8.0,
            ..Default::default()
        };
        // Floor at y=0, pink neon panel at z=-2
        let triangles = vec![
            PtTriangle {
                v0: Vec3::new(-3.0, 0.0, -3.0),
                v1: Vec3::new(3.0, 0.0, -3.0),
                v2: Vec3::new(3.0, 0.0, 3.0),
                n0: Vec3::Y,
                n1: Vec3::Y,
                n2: Vec3::Y,
                uv0: Vec2::ZERO,
                uv1: Vec2::X,
                uv2: Vec2::ONE,
                c0: Vec3::ONE,
                c1: Vec3::ONE,
                c2: Vec3::ONE,
                material: 0,
            },
            PtTriangle {
                v0: Vec3::new(-3.0, 0.0, -3.0),
                v1: Vec3::new(3.0, 0.0, 3.0),
                v2: Vec3::new(-3.0, 0.0, 3.0),
                n0: Vec3::Y,
                n1: Vec3::Y,
                n2: Vec3::Y,
                uv0: Vec2::ZERO,
                uv1: Vec2::ONE,
                uv2: Vec2::Y,
                c0: Vec3::ONE,
                c1: Vec3::ONE,
                c2: Vec3::ONE,
                material: 0,
            },
            PtTriangle {
                v0: Vec3::new(-1.0, 0.5, -2.0),
                v1: Vec3::new(1.0, 0.5, -2.0),
                v2: Vec3::new(1.0, 2.0, -2.0),
                n0: Vec3::Z,
                n1: Vec3::Z,
                n2: Vec3::Z,
                uv0: Vec2::ZERO,
                uv1: Vec2::X,
                uv2: Vec2::ONE,
                c0: Vec3::ONE,
                c1: Vec3::ONE,
                c2: Vec3::ONE,
                material: 1,
            },
            PtTriangle {
                v0: Vec3::new(-1.0, 0.5, -2.0),
                v1: Vec3::new(1.0, 2.0, -2.0),
                v2: Vec3::new(-1.0, 2.0, -2.0),
                n0: Vec3::Z,
                n1: Vec3::Z,
                n2: Vec3::Z,
                uv0: Vec2::ZERO,
                uv1: Vec2::ONE,
                uv2: Vec2::Y,
                c0: Vec3::ONE,
                c1: Vec3::ONE,
                c2: Vec3::ONE,
                material: 1,
            },
        ];
        PtScene {
            triangles,
            materials: vec![floor_mat, neon_mat],
            textures: Vec::new(),
            lights: vec![PtLight {
                kind: PtLightKind::Point,
                position: Vec3::new(0.0, 2.5, 0.0),
                direction: Vec3::NEG_Y,
                right: Vec3::X,
                up: Vec3::Z,
                color: Vec3::ONE,
                power: 15.0,
                range: 15.0,
                width: 0.2,
                height: 0.2,
                radius: 0.1,
                inner_cos: 0.0,
                outer_cos: 0.0,
                cast_shadow: true,
                light_only: false,
                ies_lut: None,
            }],
            env: PtEnvironment {
                sky: PtSkyMode::SolidColor(Vec3::splat(0.05)),
                env_intensity: 1.0,
                sky_scale: 1.0,
                exposure_gain: 1.0,
                transparent_bg: false,
                fog_enabled: false,
                fog_density: 0.0,
                fog_height_falloff: 0.0,
                fog_base_height: 0.0,
                fog_mie_g: 0.55,
                fog_color: Vec3::ZERO,
                sun_dir: None,
                sun_color: Vec3::ONE,
                sun_strength: 0.0,
                sun_angular_radius: 0.008,
                section_plane: None,
            },
            cache_key: 0,
        }
    }

    #[test]
    fn studio_progressive_emits_chunks_and_illuminates_floor_from_neon() {
        let scene = test_room_scene();
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.15, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 24,
            height: 24,
            target_spp: 8,
            max_depth: 5,
            chunk_spp: 4,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let finish = AtomicBool::new(false);
        let mut updates = Vec::new();
        let out = render_studio_progressive(&scene, &cam, &cfg, &cancel, &finish, |s, t, _| {
            updates.push((s, t));
        })
        .expect("studio render must produce a StudioOutput");
        assert_eq!(updates, vec![(4, 8), (8, 8)]);
        assert_eq!(out.spp_done, 8);
        let bright = out
            .rgba_linear
            .iter()
            .filter(|px| px[0] > 0.2 || px[1] > 0.2 || px[2] > 0.2)
            .count();
        assert!(bright > 20, "neon + lamp scene must be bright, got {bright}");
    }

    #[test]
    fn studio_finish_early_stops_after_first_chunk() {
        let scene = test_room_scene();
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::NEG_Z,
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 16,
            max_depth: 4,
            chunk_spp: 4,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let finish = AtomicBool::new(false);
        let out = render_studio_progressive(&scene, &cam, &cfg, &cancel, &finish, |s, _, _| {
            if s >= 4 {
                finish.store(true, Ordering::Relaxed);
            }
        })
        .expect("finish_early still returns the interim image");
        assert_eq!(out.spp_done, 4);
    }

    #[test]
    fn studio_hidden_emissive_fixture_invisible_to_camera_still_illuminates_floor() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.env.sky = PtSkyMode::SolidColor(Vec3::ZERO);
        scene.materials[1].emissive_fixture_visible = false;
        scene.materials[1].emissive_intensity = 10.0;
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::NEG_Z,
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 8,
            max_depth: 4,
            chunk_spp: 8,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let finish = AtomicBool::new(false);
        let out = render_studio_progressive(&scene, &cam, &cfg, &cancel, &finish, |_, _, _| {})
            .expect("render succeeds");
        // Center pixel looks directly at hidden emissive wall -> sees black sky behind it
        let center = out.rgba_linear[8 * 16 + 8];
        assert!(center[0] < 0.05, "hidden fixture must not show on camera rays: {center:?}");
        // Bottom pixels look at the floor -> illuminated by the hidden emissive via NEE
        let floor_px = out.rgba_linear[14 * 16 + 8];
        assert!(
            floor_px[0] > 0.02 || floor_px[1] > 0.02 || floor_px[2] > 0.02,
            "floor must still receive light from hidden emissive fixture: {floor_px:?}"
        );
    }

    #[test]
    fn studio_disc_light_only_illuminates_forward_hemisphere() {
        let mut scene = test_room_scene();
        scene.materials.truncate(1);
        scene.triangles.truncate(2); // floor only at y=0
        scene.env.sky = PtSkyMode::SolidColor(Vec3::ZERO);
        scene.lights = vec![PtLight {
            kind: PtLightKind::Disc,
            position: Vec3::new(0.0, 1.5, 0.0),
            direction: Vec3::Y, // aimed UP away from the floor
            right: Vec3::X,
            up: Vec3::NEG_Z,
            color: Vec3::ONE,
            power: 50.0,
            range: 15.0,
            width: 0.2,
            height: 0.2,
            radius: 0.1,
            inner_cos: 0.0,
            outer_cos: 0.0,
            cast_shadow: true,
            light_only: false,
            ies_lut: None,
        }];
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.35, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 12,
            height: 12,
            target_spp: 4,
            max_depth: 2,
            chunk_spp: 4,
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let finish = AtomicBool::new(false);
        let out = render_studio_progressive(&scene, &cam, &cfg, &cancel, &finish, |_, _, _| {})
            .expect("render succeeds");
        let max_val = out.rgba_linear.iter().map(|p| p[0]).fold(0.0f32, f32::max);
        assert!(max_val < 1e-4, "upward disc light must not spill behind onto floor: {max_val}");
    }

    #[test]
    fn studio_ggx_vndf_conserves_energy_in_white_furnace() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.triangles.truncate(2);
        scene.materials[0] = PtMaterial {
            albedo: Vec3::ONE,
            metallic: 1.0,
            roughness: 0.25,
            ..Default::default()
        };
        scene.env.sky = PtSkyMode::SolidColor(Vec3::ONE);
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.0, 1.0),
            forward: Vec3::new(0.0, -0.5, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 45f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 8,
            height: 8,
            target_spp: 32,
            max_depth: 5,
            chunk_spp: 32,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("furnace test succeeds");
        for px in &out.rgba_linear {
            assert!(px[0] <= 1.08 && px[1] <= 1.08 && px[2] <= 1.08, "white furnace gain > 1: {px:?}");
        }
    }

    #[test]
    fn studio_analytic_rect_light_visible_in_chrome_mirror_reflection() {
        let mut scene = test_room_scene();
        scene.triangles.truncate(2);
        scene.materials[0] = PtMaterial {
            albedo: Vec3::ONE,
            metallic: 1.0,
            roughness: 0.02,
            ..Default::default()
        };
        scene.env.sky = PtSkyMode::SolidColor(Vec3::ZERO);
        scene.lights = vec![PtLight {
            kind: PtLightKind::Rect,
            position: Vec3::new(0.0, 2.0, -2.0),
            direction: Vec3::NEG_Y,
            right: Vec3::X,
            up: Vec3::Z,
            color: Vec3::new(0.9, 0.95, 1.0),
            power: 40.0,
            range: 20.0,
            width: 2.0,
            height: 2.0,
            radius: 0.5,
            inner_cos: 0.0,
            outer_cos: 0.0,
            cast_shadow: false,
            light_only: false,
            ies_lut: None,
        }];
        let cam = PtCamera {
            origin: Vec3::new(0.0, 2.0, 2.0),
            forward: Vec3::new(0.0, -0.5, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 8,
            max_depth: 4,
            chunk_spp: 8,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("mirror rect light reflection succeeds");
        let max_refl = out.rgba_linear.iter().map(|p| p[0]).fold(0.0f32, f32::max);
        assert!(max_refl > 0.5, "chrome floor must reflect analytic rect light cleanly: {max_refl}");
    }

    #[test]
    fn studio_ground_shadow_catcher_produces_transparent_lit_and_shadowed_alpha() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.materials[0].is_ground = true;
        scene.materials[1] = PtMaterial {
            albedo: Vec3::splat(0.5),
            ..Default::default()
        };
        scene.triangles[2] = PtTriangle {
            v0: Vec3::new(-0.4, 1.0, -0.4),
            v1: Vec3::new(0.4, 1.0, -0.4),
            v2: Vec3::new(0.4, 1.0, 0.4),
            n0: Vec3::Y,
            n1: Vec3::Y,
            n2: Vec3::Y,
            uv0: Vec2::ZERO,
            uv1: Vec2::X,
            uv2: Vec2::ONE,
            c0: Vec3::ONE,
            c1: Vec3::ONE,
            c2: Vec3::ONE,
            material: 1,
        };
        scene.triangles[3] = PtTriangle {
            v0: Vec3::new(-0.4, 1.0, -0.4),
            v1: Vec3::new(0.4, 1.0, 0.4),
            v2: Vec3::new(-0.4, 1.0, 0.4),
            n0: Vec3::Y,
            n1: Vec3::Y,
            n2: Vec3::Y,
            uv0: Vec2::ZERO,
            uv1: Vec2::ONE,
            uv2: Vec2::Y,
            c0: Vec3::ONE,
            c1: Vec3::ONE,
            c2: Vec3::ONE,
            material: 1,
        };
        scene.env.transparent_bg = true;
        scene.env.sun_dir = Some(Vec3::Y);
        scene.env.sun_strength = 5.0;
        let cam = PtCamera {
            origin: Vec3::new(0.0, 0.5, 2.6),
            forward: Vec3::new(0.0, -0.25, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 24,
            height: 24,
            target_spp: 8,
            max_depth: 3,
            chunk_spp: 8,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("shadow catcher renders");
        let has_lit_transparent = out.rgba_linear.iter().any(|p| p[3] < 0.05);
        let has_shadow_alpha = out.rgba_linear.iter().any(|p| p[3] > 0.15 && p[3] < 0.90);
        assert!(has_lit_transparent, "lit ground must have transparent alpha");
        assert!(has_shadow_alpha, "shadowed ground under blocker must have soft shadow alpha");
    }

    #[test]
    fn studio_camera_dof_vertical_shift_and_ortho_sanity() {
        let cam_ortho = PtCamera {
            origin: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 1.0,
            aspect: 2.0,
            ortho_height: Some(4.0),
            sub_rect: None,
            aperture_radius: 0.1,
            focal_distance: 5.0,
            vertical_shift: 0.0,
        };
        let (o0, d0) = cam_ortho.ray_sample(0.0, 0.5, 0.2, 0.8);
        let (o1, d1) = cam_ortho.ray_sample(1.0, 0.5, 0.9, 0.1);
        assert!((d0 - Vec3::NEG_Z).length() < 1e-5 && (d1 - Vec3::NEG_Z).length() < 1e-5);
        assert!((o1.x - o0.x - 8.0).abs() < 1e-4, "ortho width = height*aspect = 8");

        let cam_dof = PtCamera {
            origin: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 60f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.05,
            focal_distance: 4.0,
            vertical_shift: 0.1,
        };
        let (la, da) = cam_dof.ray_sample(0.5, 0.5, 0.1, 0.1);
        let (lb, db) = cam_dof.ray_sample(0.5, 0.5, 0.9, 0.9);
        assert!((la - lb).length() > 1e-3, "aperture jitters ray origin");
        let ta = -4.0 / da.z;
        let tb = -4.0 / db.z;
        let fa = la + da * ta;
        let fb = lb + db * tb;
        assert!((fa - fb).length() < 1e-3, "thin-lens rays converge at focal distance");
    }

    #[test]
    fn studio_adaptive_sampling_converges_uniform_scene_with_fewer_samples() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.materials.truncate(1);
        scene.triangles.truncate(2);
        scene.env.sky = PtSkyMode::SolidColor(Vec3::splat(1.0));
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.5, 2.5),
            forward: Vec3::new(0.0, -0.25, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg_adapt = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 32,
            max_depth: 3,
            chunk_spp: 4,
            adaptive_sampling: true,
            adaptive_min_spp: 4,
            adaptive_noise_threshold: 0.05,
        };
        let out_a = render_studio_progressive(
            &scene,
            &cam,
            &cfg_adapt,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("adaptive render succeeds");
        let max_total = (16 * 16 * 32) as u64;
        assert!(
            out_a.total_samples_traced < max_total,
            "adaptive sampling must skip converged pixels: traced {} vs max {}",
            out_a.total_samples_traced,
            max_total
        );
        assert!(out_a.converged_pixels > 0);
    }

    #[test]
    fn studio_hdri_cdf_samples_bright_hotspot_accurately() {
        let (w, h) = (32u32, 16u32);
        let mut data = vec![[0.05f32; 3]; (w * h) as usize];
        // Bright hotspot near pixel (24, 3) -> zenith upper hemisphere
        data[3 * w as usize + 24] = [400.0, 350.0, 250.0];
        let cdf = HdriCdf::build(w, h, &data).expect("CDF builds");
        let mut rng = SmallRng::seed_from_u64(42);
        let mut upper_hits = 0usize;
        for _ in 0..64 {
            let (dir, pdf) = cdf.sample(
                rng.random(),
                rng.random(),
                rng.random(),
                rng.random(),
                &data,
            );
            assert!(pdf.is_finite() && pdf > 0.0);
            if dir.y > 0.2 {
                upper_hits += 1;
            }
        }
        assert!(upper_hits > 35, "HDRI CDF must concentrate samples on bright hotspot, got {upper_hits}");
    }

    #[test]
    fn studio_many_light_ris_evaluates_cleanly() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        for i in 0..8 {
            scene.lights.push(PtLight {
                kind: PtLightKind::Point,
                position: Vec3::new(-2.0 + i as f32 * 0.55, 1.5, -0.5),
                direction: Vec3::NEG_Y,
                right: Vec3::X,
                up: Vec3::Z,
                color: Vec3::new(1.0, 0.9, 0.8),
                power: 8.0,
                range: 12.0,
                width: 0.2,
                height: 0.2,
                radius: 0.1,
                inner_cos: 0.0,
                outer_cos: 0.0,
                cast_shadow: true,
                light_only: false,
                ies_lut: None,
            });
        }
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.35, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 12,
            height: 12,
            target_spp: 8,
            max_depth: 3,
            chunk_spp: 8,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("many-light RIS renders");
        let avg: f32 = out.rgba_linear.iter().map(|p| p[0]).sum::<f32>() / out.rgba_linear.len() as f32;
        assert!(avg.is_finite() && avg > 0.05, "many-light RIS must illuminate floor cleanly: {avg}");
    }

    #[test]
    fn studio_section_plane_clips_wall_and_admits_light() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.env.sky = PtSkyMode::SolidColor(Vec3::new(0.8, 0.9, 1.0));
        // Section cut removes z < -1.0 => plane z_n = -1, d = -1 => -z - 1 > 0 => z < -1 clipped
        scene.env.section_plane = Some([0.0, 0.0, -1.0, -1.0]);
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::NEG_Z,
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 45f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 12,
            height: 12,
            target_spp: 4,
            max_depth: 2,
            chunk_spp: 4,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("section cut render succeeds");
        // Center pixel looked at z=-2 neon panel (clipped away), so now sees blue sky (b > r)
        let center = out.rgba_linear[6 * 12 + 6];
        assert!(center[2] > center[0], "clipped neon panel must expose blue sky: {center:?}");
    }

    #[test]
    fn studio_ies_lut_and_edge_bevel_produce_valid_shading() {
        let mut lut = [0.0f32; 91];
        for i in 0..=10 {
            lut[i] = 1.0 - (i as f32 / 10.0);
        }
        assert!((eval_ies_lut(&lut, Vec3::NEG_Y, Vec3::NEG_Y) - 1.0).abs() < 1e-4);
        assert!(eval_ies_lut(&lut, Vec3::X, Vec3::NEG_Y) < 1e-4);

        let mut scene = test_room_scene();
        scene.materials[0].edge_bevel_mm = 12.0;
        scene.lights[0].ies_lut = Some(lut);
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.35, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 12,
            height: 12,
            target_spp: 4,
            max_depth: 3,
            chunk_spp: 4,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("IES + edge bevel render succeeds");
        assert!(out.rgba_linear.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
    }

    #[test]
    fn gpu_matches_cpu_cornell_and_lights() {
        let scene = test_room_scene();
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.35, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 24,
            height: 24,
            target_spp: 16,
            max_depth: 4,
            chunk_spp: 8,
            adaptive_sampling: false,
            ..Default::default()
        };
        let cpu_out = render_studio_progressive_cpu(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("CPU studio render");
        assert_eq!(cpu_out.backend_used, "CPU");

        let auto_out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("Auto studio render");
        eprintln!("[StudioPT test] probe = {:?}", crate::gpu::probe_gpu());
        eprintln!("[StudioPT test] auto backend_used = {}", auto_out.backend_used);

        let mean_luma = |buf: &[[f32; 4]]| -> f32 {
            buf.iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .sum::<f32>()
                / buf.len().max(1) as f32
        };
        let cpu_luma = mean_luma(&cpu_out.rgba_linear);
        let auto_luma = mean_luma(&auto_out.rgba_linear);
        assert!(cpu_luma > 0.01 && auto_luma > 0.01);
        let rel_diff = (cpu_luma - auto_luma).abs() / cpu_luma.max(1e-4);
        assert!(
            rel_diff < 0.25,
            "GPU and CPU room brightness should agree closely: cpu={cpu_luma}, auto={auto_luma}"
        );
    }

    #[test]
    fn gpu_cpu_fallback_env_override() {
        let mut scene = test_room_scene();
        scene.materials[0].edge_bevel_mm = 5.0; // triggers CPU fallback even when GPU feature active
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::NEG_Z,
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 8,
            height: 8,
            target_spp: 2,
            max_depth: 2,
            chunk_spp: 2,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("CPU fallback succeeds");
        assert_eq!(out.backend_used, "CPU");
    }

    #[test]
    fn sah_bvh_handles_large_floor_and_dense_cluster() {
        let mut scene = test_room_scene();
        scene.triangles.truncate(2);
        // Large floor + dense 120-tri cluster of tiny quads near origin
        scene.triangles[0].v0 = Vec3::new(-50.0, 0.0, -50.0);
        scene.triangles[0].v1 = Vec3::new(50.0, 0.0, -50.0);
        scene.triangles[0].v2 = Vec3::new(50.0, 0.0, 50.0);
        scene.triangles[1].v0 = Vec3::new(-50.0, 0.0, -50.0);
        scene.triangles[1].v1 = Vec3::new(50.0, 0.0, 50.0);
        scene.triangles[1].v2 = Vec3::new(-50.0, 0.0, 50.0);
        for i in 0..60 {
            let x = (i % 10) as f32 * 0.04;
            let z = (i / 10) as f32 * 0.04;
            let y = 0.5 + (i % 3) as f32 * 0.02;
            scene.triangles.push(PtTriangle {
                v0: Vec3::new(x, y, z),
                v1: Vec3::new(x + 0.03, y, z),
                v2: Vec3::new(x + 0.03, y, z + 0.03),
                n0: Vec3::Y,
                n1: Vec3::Y,
                n2: Vec3::Y,
                uv0: Vec2::ZERO,
                uv1: Vec2::X,
                uv2: Vec2::ONE,
                c0: Vec3::ONE,
                c1: Vec3::ONE,
                c2: Vec3::ONE,
                material: 0,
            });
        }
        let bvh = StudioBvh::build(&scene);
        let hit_cluster = bvh.intersect(&scene, Vec3::new(0.05, 2.0, 0.05), Vec3::NEG_Y, 100.0);
        assert!(hit_cluster.is_some() && hit_cluster.unwrap().point.y > 0.4);
        let hit_floor = bvh.intersect(&scene, Vec3::new(-25.0, 2.0, -25.0), Vec3::NEG_Y, 100.0);
        assert!(hit_floor.is_some() && hit_floor.unwrap().point.y.abs() < 1e-4);
    }

    #[test]
    fn geosky_builds_cdf_and_converges_cleanly() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.materials.truncate(1);
        scene.triangles.truncate(2);
        let mut sky_params = PtSkyParams::default();
        sky_params.sun_dir = Vec3::new(0.3, 0.7, -0.5).normalize();
        sky_params.elevation_deg = 45.0;
        sky_params.with_sun = true;
        scene.env.sky = PtSkyMode::GeoSky(sky_params);
        scene.env.sun_dir = Some(sky_params.sun_dir);
        scene.env.sun_strength = 4.0;
        let bvh = StudioBvh::build(&scene);
        assert!(bvh.geosky_lut.is_some(), "GeoSky must prebake shared LUT");
        assert!(bvh.hdri_cdf.is_some(), "GeoSky must build importance CDF");
        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.2, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 8,
            max_depth: 3,
            chunk_spp: 4,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("GeoSky CDF render succeeds");
        assert!(out.rgba_linear.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
        let mean_b = out.rgba_linear.iter().map(|p| p[2]).sum::<f32>() / out.rgba_linear.len() as f32;
        assert!(mean_b > 0.02, "GeoSky should illuminate scene cleanly: {mean_b}");
    }

    #[test]
    fn thin_walled_glass_transmits_straight_without_tir() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.triangles.truncate(2);
        // Steep-angled single-plane window pane at z=0 facing +Z/+Y
        scene.materials = vec![PtMaterial {
            albedo: Vec3::ONE,
            roughness: 0.01,
            transmission: 1.0,
            ior: 1.52,
            thin_walled: true,
            ..Default::default()
        }];
        let p0 = Vec3::new(-3.0, -3.0, 0.0);
        let p1 = Vec3::new(3.0, -3.0, 0.0);
        let p2 = Vec3::new(3.0, 3.0, 0.0);
        let p3 = Vec3::new(-3.0, 3.0, 0.0);
        scene.triangles[0] = PtTriangle {
            v0: p0,
            v1: p1,
            v2: p2,
            n0: Vec3::Z,
            n1: Vec3::Z,
            n2: Vec3::Z,
            uv0: Vec2::ZERO,
            uv1: Vec2::X,
            uv2: Vec2::ONE,
            c0: Vec3::ONE,
            c1: Vec3::ONE,
            c2: Vec3::ONE,
            material: 0,
        };
        scene.triangles[1] = PtTriangle {
            v0: p0,
            v1: p2,
            v2: p3,
            n0: Vec3::Z,
            n1: Vec3::Z,
            n2: Vec3::Z,
            uv0: Vec2::ZERO,
            uv1: Vec2::ONE,
            uv2: Vec2::Y,
            c0: Vec3::ONE,
            c1: Vec3::ONE,
            c2: Vec3::ONE,
            material: 0,
        };
        scene.env.sky = PtSkyMode::SolidColor(Vec3::new(0.8, 0.9, 1.0));
        // Look through glass at grazing ~70 deg angle — solid glass would TIR/bend, thin_walled sees sky cleanly
        let cam = PtCamera {
            origin: Vec3::new(-1.5, 0.0, 1.0),
            forward: Vec3::new(0.85, 0.0, -0.45).normalize(),
            right: Vec3::new(0.45, 0.0, 0.85).normalize(),
            up: Vec3::Y,
            vfov_rad: 30f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 12,
            height: 12,
            target_spp: 8,
            max_depth: 4,
            chunk_spp: 4,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("thin-walled glass renders");
        let center = out.rgba_linear[6 * 12 + 6];
        assert!(
            center[2] > 0.55,
            "thin-walled architectural glass must transmit sky without TIR blackening: {center:?}"
        );
    }

    #[test]
    fn window_portal_detection_and_gpu_cpu_parity() {
        let mut scene = test_room_scene();
        scene.lights.clear();
        scene.materials[1] = PtMaterial {
            albedo: Vec3::ONE,
            roughness: 0.02,
            transmission: 0.95,
            thin_walled: true,
            ..Default::default()
        };
        scene.env.sky = PtSkyMode::GeoSky(PtSkyParams::default());
        let bvh = StudioBvh::build(&scene);
        assert_eq!(bvh.portal_tris.len(), 2, "must detect both window pane triangles as portals");

        let cam = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.35, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 16,
            max_depth: 4,
            chunk_spp: 4,
            adaptive_sampling: false,
            ..Default::default()
        };
        let cpu_out = render_studio_progressive_cpu(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("CPU portal render");
        let gpu_out = render_studio_progressive(
            &scene,
            &cam,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("Auto/GPU portal render");
        let mean_luma = |buf: &[[f32; 4]]| -> f32 {
            buf.iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .sum::<f32>()
                / buf.len() as f32
        };
        let c = mean_luma(&cpu_out.rgba_linear);
        let g = mean_luma(&gpu_out.rgba_linear);
        assert!(c > 0.02 && g > 0.02);
        let rel = (c - g).abs() / c.max(1e-4);
        assert!(rel < 0.25, "portal + GeoSky CPU/GPU parity: cpu={c}, gpu={g}");
    }

    #[test]
    fn gpu_cached_rerender_camera_move_matches_fresh() {
        let mut scene = test_room_scene();
        scene.cache_key = 0xCAFE_BABE_1234_5678;
        let cam_a = PtCamera {
            origin: Vec3::new(0.0, 1.2, 2.5),
            forward: Vec3::new(0.0, -0.25, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cam_b = PtCamera {
            origin: Vec3::new(0.8, 1.8, 2.2),
            forward: Vec3::new(-0.3, -0.4, -1.0).normalize(),
            right: Vec3::X,
            up: Vec3::Y,
            vfov_rad: 50f32.to_radians(),
            aspect: 1.0,
            ortho_height: None,
            sub_rect: None,
            aperture_radius: 0.0,
            focal_distance: 10.0,
            vertical_shift: 0.0,
        };
        let cfg = StudioRenderConfig {
            width: 16,
            height: 16,
            target_spp: 8,
            max_depth: 4,
            chunk_spp: 4,
            adaptive_sampling: false,
            ..Default::default()
        };
        let out_a = render_studio_progressive(
            &scene,
            &cam_a,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("cached render A");
        let out_b = render_studio_progressive(
            &scene,
            &cam_b,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("cached render B");
        let cpu_b = render_studio_progressive_cpu(
            &scene,
            &cam_b,
            &cfg,
            &AtomicBool::new(false),
            &AtomicBool::new(false),
            |_, _, _| {},
        )
        .expect("CPU reference B");
        let diff_ab: f32 = out_a
            .rgba_linear
            .iter()
            .zip(out_b.rgba_linear.iter())
            .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
            .sum::<f32>();
        assert!(diff_ab > 0.5, "moved camera must render new view, not stale cache");
        let mean_luma = |buf: &[[f32; 4]]| -> f32 {
            buf.iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .sum::<f32>()
                / buf.len() as f32
        };
        let rel = (mean_luma(&out_b.rgba_linear) - mean_luma(&cpu_b.rgba_linear)).abs()
            / mean_luma(&cpu_b.rgba_linear).max(1e-4);
        assert!(rel < 0.25, "cached re-render matches CPU reference: rel={rel}");
    }
}