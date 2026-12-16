//! `.anka` project format (JSON) — File menu.
//!
//! One file stores the opened model + all display settings
//! the user changed: sun (including the one from the .skp file), exposure,
//! tonemapping, camera, hidden layers, material overrides
//! from the Inspector, and artificial lights (Lights menu). Opening a project =
//! loading its model then applying its settings, so the view
//! returns exactly as it was when saved. Old files / missing fields
//! still open (serde `default`); unknown fields
//! are ignored, so this format can grow without breaking old projects.

use crate::arunika_ui::{apply_material, apply_uvs, render_resolution_name, DisplayMode, MatEntry, RenderMode, RenderQuality, RenderResolution, TourWaypoint, UiState};
use crate::lights::LightState;
use crate::{OrbitState, SunSettings};
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use bevy::render::mesh::Mesh;
use bevy::render::view::Tonemapping;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Current format version.
pub const PROJECT_VERSION: u32 = 1;

/// Number of version-history backups kept per project.
pub const MAX_VERSIONS: usize = 10;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SunState {
    #[serde(default = "default_azimuth")]
    pub azimuth_deg: f32,
    #[serde(default = "default_elevation")]
    pub elevation_deg: f32,
    #[serde(default = "default_intensity")]
    pub intensity: f32,
    #[serde(default = "default_sun_temperature")]
    pub temperature_kelvin: f32,
    #[serde(default)]
    pub north_offset_deg: f32,
}

// Manual Default: derived Default would give 0°/0 lx, and serde's
// field-missing `default` calls this when the whole `sun` object is
// absent from an old project file — the sun must stay the 318°/48°
// default, not drop to zero.
impl Default for SunState {
    fn default() -> Self {
        Self {
            azimuth_deg: default_azimuth(),
            elevation_deg: default_elevation(),
            intensity: default_intensity(),
            temperature_kelvin: default_sun_temperature(),
            north_offset_deg: 0.0,
        }
    }
}

fn default_sun_temperature() -> f32 {
    6500.0
}

fn default_azimuth() -> f32 {
    318.0
}
fn default_elevation() -> f32 {
    48.0
}
fn default_intensity() -> f32 {
    30_000.0
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CameraState {
    #[serde(default)]
    pub target: [f32; 3],
    #[serde(default = "default_yaw")]
    pub yaw: f32,
    #[serde(default = "default_pitch")]
    pub pitch: f32,
    #[serde(default = "default_distance")]
    pub distance: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.0],
            yaw: default_yaw(),
            pitch: default_pitch(),
            distance: default_distance(),
        }
    }
}

fn default_yaw() -> f32 {
    45f32.to_radians()
}
fn default_pitch() -> f32 {
    20f32.to_radians()
}
fn default_distance() -> f32 {
    12.0
}

/// One material override row from the Inspector, matched to materials
/// by name when the project is opened (materials not in the
/// the model are ignored — e.g. the model is replaced with a version whose name
/// changed).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MaterialOverride {
    pub name: String,
    #[serde(default)]
    pub albedo: [f32; 3],
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub metallic: f32,
    /// Specular transmission (glass): 0 = opaque, 1 = all light
    /// passes through. Default 0 — old project files still look the same.
    #[serde(default)]
    pub transmission: f32,
    /// Diffuse transmission / subsurface scattering (wax, jade, skin,
    /// leaves). Default 0.
    #[serde(default)]
    pub subsurface: f32,
    /// Cutout alpha (Custom Alpha): 0 = off; > 0 = threshold
    /// AlphaMode::Mask. Default 0.
    #[serde(default)]
    pub alpha_mask: f32,
    /// Clearcoat (Car Paint): 0 = none, 1 = full clearcoat.
    /// Default 0.
    #[serde(default)]
    pub clearcoat: f32,
    /// Refractive index. Default 1.5 (Bevy default).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Volume thickness (meters). Default 0.
    #[serde(default)]
    pub thickness: f32,
    /// Glass attenuation color. Default white.
    #[serde(default = "default_white3")]
    pub attenuation_color: [f32; 3],
    /// Attenuation absorption distance (meters). Default 20 = practically clear.
    #[serde(default = "default_attenuation_distance")]
    pub attenuation_distance: f32,
    /// Anisotropy strength. Default 0.
    #[serde(default)]
    pub anisotropy_strength: f32,
    /// Anisotropy direction, degrees. Default 0.
    #[serde(default)]
    pub anisotropy_rotation_deg: f32,
    /// Specular reflection color. Default white.
    #[serde(default = "default_white3")]
    pub specular_tint: [f32; 3],
    /// Render both sides. Default false.
    #[serde(default)]
    pub double_sided: bool,
    /// Unlit (screen). Default false.
    #[serde(default)]
    pub unlit: bool,
    /// Parallax / displacement scale. Default 0 = off.
    #[serde(default)]
    pub parallax_scale: f32,
    /// Normal map strength (0 = flat, 1 = map as-is). Only
    /// meaningful when the material has a Normal map.
    #[serde(default = "default_one")]
    pub normal: f32,
    /// Specular reflectance F0 (0..1). Default 0.5 = Bevy default,
    /// so old project files still look the same.
    #[serde(default = "default_specular")]
    pub specular: f32,
    /// AO map strength (0 = no AO, 1 = map as-is). Only
    /// meaningful when the material has an AO map.
    #[serde(default = "default_one")]
    pub ao: f32,
    /// Roughness map strength (0 = map off, 1 = map full). Only
    /// meaningful when the material has a Rough map. Default 1.0.
    #[serde(default = "default_one")]
    pub rough_strength: f32,
    /// Metallic map strength (0 = map off, 1 = map full).
    /// Default 1.0.
    #[serde(default = "default_one")]
    pub metal_strength: f32,
    /// Map on or off (per-slot toggle in the Map section). Off =
    /// effect removed without deleting the map. Default on.
    #[serde(default = "default_true")]
    pub normal_on: bool,
    #[serde(default)]
    pub normal_flip_y: bool,
    #[serde(default = "default_true")]
    pub rough_on: bool,
    #[serde(default = "default_true")]
    pub metal_on: bool,
    #[serde(default = "default_true")]
    pub ao_on: bool,
    #[serde(default = "default_true")]
    pub depth_on: bool,
    #[serde(default = "default_true")]
    pub depth_invert: bool,
    /// Absolute path of the map the user picked in the material editor
    /// (None = no map / map from the .skp file). Stored so
    /// the project can reload its maps from disk.
    #[serde(default)]
    pub base_map: Option<String>,
    #[serde(default)]
    pub normal_map: Option<String>,
    #[serde(default)]
    pub rough_map: Option<String>,
    #[serde(default)]
    pub metal_map: Option<String>,
    #[serde(default)]
    pub ao_map: Option<String>,
    #[serde(default)]
    pub depth_map: Option<String>,
    /// Normal / Roughness / Depth maps auto-generated from the Base map
    /// (not from a file). Stored so a reopened project
    /// can regenerate its maps from the Base. Default false — old
    /// project files still look the same.
    #[serde(default)]
    pub normal_auto: bool,
    #[serde(default)]
    pub rough_auto: bool,
    #[serde(default)]
    pub ao_auto: bool,
    #[serde(default)]
    pub depth_auto: bool,
    #[serde(default)]
    pub emissive: bool,
    #[serde(default = "default_emissive_intensity")]
    pub emissive_intensity: f32,
    #[serde(default)]
    pub emissive_range: f32,
    #[serde(default)]
    pub emissive_light_only: bool,
    #[serde(default = "default_true")]
    pub emissive_fixture_visible: bool,
    #[serde(default)]
    pub emissive_cast_shadow: bool,
    #[serde(default)]
    pub emissive_color: [f32; 3],
    #[serde(default = "default_true")]
    pub cast_shadow: bool,
    #[serde(default = "default_uv")]
    pub uv_stretch: [f32; 2],
    #[serde(default)]
    pub uv_offset: [f32; 2],
    #[serde(default)]
    pub uv_rotate_deg: f32,
    /// Template texture scale ("Texture & Template Controls" section).
    /// 1 = as-is. Old project files lack this field.
    #[serde(default = "default_one")]
    pub tex_scale: f32,
    /// Template texture rotation, degrees. Old files -> default 0.
    #[serde(default)]
    pub tex_rot_deg: f32,
    /// Manual texture flip (UV section, user request 2026-11-25):
    /// mirror UVs left-right / top-bottom. Old files lack this
    /// field -> default off.
    #[serde(default)]
    pub uv_flip_h: bool,
    #[serde(default)]
    pub uv_flip_v: bool,
    #[serde(default)]
    pub triplanar_uv: bool,
    #[serde(default)]
    pub edge_bevel_mm: f32,
    #[serde(default = "default_template")]
    pub template: String,
    #[serde(default)]
    pub arch_preset: Option<String>,
}

impl Default for MaterialOverride {
    fn default() -> Self {
        Self {
            name: String::new(),
            albedo: [0.0, 0.0, 0.0],
            roughness: default_roughness(),
            opacity: default_opacity(),
            metallic: 0.0,
            transmission: 0.0,
            subsurface: 0.0,
            alpha_mask: 0.0,
            clearcoat: 0.0,
            ior: default_ior(),
            thickness: 0.0,
            attenuation_color: default_white3(),
            attenuation_distance: default_attenuation_distance(),
            anisotropy_strength: 0.0,
            anisotropy_rotation_deg: 0.0,
            specular_tint: default_white3(),
            double_sided: false,
            unlit: false,
            parallax_scale: 0.0,
            normal: 1.0,
            specular: 0.5,
            ao: 1.0,
            rough_strength: 1.0,
            metal_strength: 1.0,
            normal_on: true,
            normal_flip_y: false,
            rough_on: true,
            metal_on: true,
            ao_on: true,
            depth_on: true,
            depth_invert: true,
            base_map: None,
            normal_map: None,
            rough_map: None,
            metal_map: None,
            ao_map: None,
            depth_map: None,
            normal_auto: false,
            rough_auto: false,
            ao_auto: true,
            depth_auto: false,
            emissive: false,
            emissive_intensity: default_emissive_intensity(),
            emissive_range: 0.0,
            emissive_light_only: false,
            emissive_fixture_visible: true,
            emissive_cast_shadow: false,
            emissive_color: [0.0, 0.0, 0.0],
            cast_shadow: true,
            uv_stretch: default_uv(),
            uv_offset: [0.0, 0.0],
            uv_rotate_deg: 0.0,
            tex_scale: 1.0,
            tex_rot_deg: 0.0,
            uv_flip_h: false,
            uv_flip_v: false,
            triplanar_uv: false,
            edge_bevel_mm: 0.0,
            template: default_template(),
            arch_preset: None,
        }
    }
}

fn default_roughness() -> f32 {
    0.9
}
fn default_opacity() -> f32 {
    1.0
}
fn default_emissive_intensity() -> f32 {
    1.0
}
fn default_one() -> f32 {
    1.0
}
fn default_specular() -> f32 {
    0.5
}
fn default_ior() -> f32 {
    1.5
}
fn default_white3() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}
fn default_attenuation_distance() -> f32 {
    20.0
}
fn default_true() -> bool {
    true
}
fn default_uv() -> [f32; 2] {
    [1.0, 1.0]
}
fn default_template() -> String {
    "Custom".to_string()
}

/// Moving one model object (Group/Component) with the gizmo:
/// translate + rotate + scale RELATIVE to the object's centroid (parent
/// entity is centered on the centroid; see `ObjectRoot`). Stored in
/// `.anka` by object NAME (unique name per file — see the loader),
/// so it still matches even when the node order changes.
/// Manual Default (not derive): scale 1.0 and identity rotation —
/// derive would give scale 0.0, and `or_default()` during a gizmo drag
/// would make the object vanish (scale 0) on the first drag.
impl Default for ObjectMove {
    fn default() -> Self {
        ObjectMove { translation: [0.0; 3], rotation: [0.0, 0.0, 0.0, 1.0], scale: 1.0, mirror: [false; 3] }
    }
}

/// PartialEq for undo snapshot comparison (update 29 item 8).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ObjectMove {
    /// Offset (meters, world) from the file position.
    #[serde(default)]
    pub translation: [f32; 3],
    /// Rotation (quaternion xyzw) around the centroid.
    #[serde(default = "default_identity_quat")]
    pub rotation: [f32; 4],
    /// Uniform scale (1 = file size).
    #[serde(default = "default_object_scale")]
    pub scale: f32,
    /// Mirror per axis (Flip X/Y/Z): true = that axis has a
    /// negative scale. Used by `apply_to` — child meshes need their cull_mode
    /// flipped (see `sync_object_moves`), otherwise a mirrored object
    /// is seen from the inside (reversed winding).
    #[serde(default)]
    pub mirror: [bool; 3],
}

fn default_identity_quat() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

fn default_object_scale() -> f32 {
    1.0
}

impl ObjectMove {
    /// Combine into the parent Transform: position = centroid + offset.
    /// Per-axis scale follows the mirror sign (Flip): mirrored axes
    /// get a negative scale.
    pub fn apply_to(&self, centroid: [f32; 3]) -> (Vec3, Quat, Vec3) {
        (
            Vec3::new(
                centroid[0] + self.translation[0],
                centroid[1] + self.translation[1],
                centroid[2] + self.translation[2],
            ),
            Quat::from_array(self.rotation),
            Vec3::new(
                self.scale * if self.mirror[0] { -1.0 } else { 1.0 },
                self.scale * if self.mirror[1] { -1.0 } else { 1.0 },
                self.scale * if self.mirror[2] { -1.0 } else { 1.0 },
            ),
        )
    }
}

/// Object group (Edit > Group): members are stored by object NAME
/// (unique per file — see the loader), so they still match even when
/// the node order changes; `transform` is the group root's world
/// position/rotation/scale (ObjectMove with centroid [0,0,0]).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ObjectGroup {
    pub name: String,
    pub members: Vec<String>,
    #[serde(default)]
    pub transform: ObjectMove,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ProjectFile {
    pub version: u32,
    /// Absolute path of the model (.skp/.obj). None = empty scene.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    #[serde(default)]
    pub sun: SunState,
    #[serde(default)]
    pub exposure_ev: f32,
    /// Bloom strength (Effect). Old files lack this field ->
    /// default 0.25 (camera value).
    #[serde(default = "default_bloom_intensity")]
    pub bloom_intensity: f32,
    #[serde(default = "default_tonemapping_name")]
    pub tonemapping: String,
    #[serde(default = "default_true")]
    pub agx_punchy: bool,
    /// Shadow quality (Effect). Old files lack this field
    /// -> default "On" (current state).
    #[serde(default = "default_shadow_quality_name")]
    pub shadow_quality: String,
    /// Auto Exposure (Effect). Old files lack this field ->
    /// default on (user's choice 2026-11-24).
    #[serde(default = "default_auto_exposure")]
    pub auto_exposure: bool,
    /// Auto Exposure max boost (EV). Old files lack this
    /// field -> default 2.0.
    #[serde(default = "default_auto_exposure_max_boost")]
    pub auto_exposure_max_boost: f32,
    /// Shadow brightness (Effect): ambient light multiplier. Old files
    /// lack this field -> default 1.0 (current state).
    #[serde(default = "default_shadow_brightness")]
    pub shadow_brightness: f32,
    /// Soft shadows / PCSS (Effect). Old files lack this field
    /// -> default on (choice 2026-11-24).
    #[serde(default = "default_soft_shadows")]
    pub soft_shadows: bool,
    /// Temporal anti-aliasing / TAA (Effect). Old files lack this
    /// field -> default on (choice 2026-11-24: smooths noise
    /// SSR/PCSS so reflections stay stable while the camera is still).
    #[serde(default = "default_taa_enabled")]
    pub taa_enabled: bool,
    /// SMAA anti-aliasing (Effect, user request 2026-11-24:
    /// rough straight lines). Old files lack this field -> default
    /// off (TAA stays the default).
    #[serde(default = "default_smaa_enabled")]
    pub smaa_enabled: bool,
    /// Screen-space reflections (Effect, update 34): screen
    /// reflections. Old files lack this field -> default on
    /// (= current UiState default, `ssr_enabled: true`).
    #[serde(default = "default_ssr_enabled")]
    pub ssr_enabled: bool,
    /// VSync (Effect, user request 2026-11-24). Old files lack this
    /// field -> default on (Bevy default mode).
    #[serde(default = "default_vsync_enabled")]
    pub vsync_enabled: bool,
    /// Base render resolution (Effect, user request 2026-11-25).
    /// Old files lack this field -> default "Follow Window".
    #[serde(default = "default_render_resolution_name")]
    pub render_resolution: String,
    /// UI theme (Arunika/Light/Dark, v0.3-monochrome spec). Old
    /// files lack this field -> default "Arunika".
    #[serde(default = "default_theme_mode_name")]
    pub theme_mode: String,
    /// Free W×H for Custom render resolution. Old files lack this
    /// field -> default [1920, 1080].
    #[serde(default = "default_render_res_custom")]
    pub render_res_custom: [u32; 2],
    /// Display mode (Scene menu: Perspective / TwoPoint / Parallel /
    /// Light / Grid). Old files lack this field
    /// -> default "Perspective".
    #[serde(default = "default_display_mode_name")]
    pub display_mode: String,
    /// Render mode (bottom bar: Image / Panorama). Old files lack this
    /// field -> default "Image".
    #[serde(default = "default_render_mode_name")]
    pub render_mode: String,
    /// Render quality (Save & Render menu: Draft / Medium / High / Ultra).
    /// Old files lack this field -> default "Draft".
    #[serde(default = "default_render_quality_name")]
    pub render_quality: String,
    /// Viewport quality while working (update 25): Draft / Balanced /
    /// High — caps viewport effects only. Old files -> "Balanced".
    #[serde(default = "default_view_preset_name")]
    pub view_preset: String,
    /// Low VRAM mode (update 25). Old files -> off.
    #[serde(default)]
    pub low_vram: bool,
    /// Denoise render output with OIDN (update 22). Old files
    /// lack this field -> default off.
    #[serde(default)]
    pub denoise: bool,
    /// Live post (update 23, Post section): vignette / chromatic
    /// aberration / lens distortion / depth of field. Old files
    /// lack this field -> all off (Bevy default intensities
    /// when enabled).
    #[serde(default)]
    pub vignette_enabled: bool,
    #[serde(default = "default_vignette_intensity")]
    pub vignette_intensity: f32,
    #[serde(default = "default_vignette_radius")]
    pub vignette_radius: f32,
    #[serde(default)]
    pub ca_enabled: bool,
    #[serde(default = "default_ca_intensity")]
    pub ca_intensity: f32,
    #[serde(default)]
    pub distortion_enabled: bool,
    #[serde(default = "default_distortion_intensity")]
    pub distortion_intensity: f32,
    #[serde(default)]
    pub dof_enabled: bool,
    #[serde(default = "default_dof_focal_distance")]
    pub dof_focal_distance: f32,
    #[serde(default = "default_dof_aperture")]
    pub dof_aperture_f_stops: f32,
    #[serde(default)]
    pub dof_bokeh: bool,
    /// SSAO (update 24, Post section): contact shadows. Old files
    /// lack this field -> off (Bevy default radius + quality
    /// when enabled).
    #[serde(default)]
    pub ssao_enabled: bool,
    #[serde(default = "default_ssao_radius")]
    pub ssao_radius: f32,
    #[serde(default = "default_ssao_quality")]
    pub ssao_quality: u8,
    /// Export-time post (update 23): grain / sharpen / grading on the
    /// saved PNG. Old files -> default off.
    #[serde(default)]
    pub grain_enabled: bool,
    #[serde(default = "default_grain_amount")]
    pub grain_amount: f32,
    #[serde(default)]
    pub sharpen_enabled: bool,
    #[serde(default = "default_half")]
    pub sharpen_amount: f32,
    #[serde(default)]
    pub grade_enabled: bool,
    #[serde(default = "default_one")]
    pub grade_saturation: f32,
    #[serde(default = "default_one")]
    pub grade_contrast: f32,
    /// EXR output (update 23): linear 16-bit float .exr photo.
    /// Old files -> PNG.
    #[serde(default)]
    pub render_exr: bool,
    /// Video-only motion blur (update 23). Old files -> off.
    #[serde(default)]
    pub motion_blur_enabled: bool,
    #[serde(default = "default_half")]
    pub motion_blur_shutter: f32,
    #[serde(default = "default_mb_samples")]
    pub motion_blur_samples: u32,
    /// Transparent background + watermark (update 24). Old files -> off.
    #[serde(default)]
    pub transparent_bg: bool,
    #[serde(default)]
    pub watermark_enabled: bool,
    #[serde(default = "default_watermark_text")]
    pub watermark_text: String,
    #[serde(default = "default_watermark_opacity")]
    pub watermark_opacity: f32,
    /// Render output folder (Photo tab > Choose…). Old files lack this
    /// field -> default None (= model folder).
    #[serde(default)]
    pub render_output_dir: Option<String>,
    /// Camera tour waypoints (Tour tab). Old files lack this field
    /// -> default empty.
    #[serde(default)]
    pub tour_waypoints: Vec<TourWaypoint>,
    /// Tour leg duration (seconds, Tour tab). Old files lack this
    /// field -> default 3.0.
    #[serde(default = "default_tour_leg_seconds")]
    pub tour_leg_seconds: f32,
    /// Ground type (Environment > Ground tab), stored as a label
    /// ("Grass" / "Plain White" / "Gravel" / "Grey"). Old files
    /// lack this field -> default "Plain White" (user's choice
    /// 2026-11-24).
    #[serde(default = "default_ground")]
    pub ground: String,
    /// Ground brightness (update 25): linear multiplier 0.5–2.0. Old files
    /// lack this field -> default 1.0.
    #[serde(default = "default_ground_brightness")]
    pub ground_brightness: f32,
    #[serde(default = "default_env_intensity")]
    pub env_intensity: f32,
    /// Sky mode (Geo Sky / Custom / HDRI). Old files lack this
    /// field -> default "GeoSky".
    #[serde(default = "default_sky_mode_name")]
    pub sky_mode: String,
    /// Custom mode sky color (linear RGB). Old files lack this
    /// field -> default sky blue.
    #[serde(default = "default_custom_sky_color")]
    pub custom_sky_color: [f32; 3],
    /// HDRI/panorama file for HDRI mode. Old files lack this field
    /// -> default None.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdri_path: Option<String>,
    /// Fog (Weather > Fog). Old files lack this field ->
    /// default off.
    #[serde(default)]
    pub fog: bool,
    /// Fog density. Old files lack this field -> default
    /// 0.008.
    #[serde(default = "default_fog_density")]
    pub fog_density: f32,
    /// Refractive Glass / Caustics (Environment). Old files without this field default true.
    #[serde(default = "default_caustics")]
    pub caustics: bool,
    #[serde(default = "default_fov")]
    pub fov_h_deg: f32,
    #[serde(default = "default_focal")]
    pub focal_mm: f32,
    #[serde(default = "default_mouse_sensitivity")]
    pub mouse_sensitivity: f32,
    #[serde(default)]
    pub hidden_layers: Vec<String>,
    #[serde(default)]
    pub materials: Vec<MaterialOverride>,
    /// Artificial lights (Lights menu). Old files lack this field
    /// -> default empty, no old lights are lost.
    #[serde(default)]
    pub lights: Vec<LightState>,
    /// User-made materials ("+" button in the Materials list).
    /// Also stored as overrides — when the project is opened, these materials
    /// are recreated before the model is built.
    #[serde(default)]
    pub custom_materials: Vec<MaterialOverride>,
    /// Layer -> name of the material assigned to that layer
    /// (material editor > "Apply to layer"). Empty = none.
    #[serde(default)]
    pub layer_materials: std::collections::HashMap<String, String>,
    /// Model object moves by gizmo (object name -> translate/rotate/
    /// scale relative to centroid). Old files lack this field ->
    /// default empty (objects at file positions).
    #[serde(default)]
    pub object_moves: std::collections::HashMap<String, ObjectMove>,
    /// Object groups (Edit > Group). Old files lack this field
    /// -> default empty.
    #[serde(default)]
    pub groups: Vec<ObjectGroup>,
    /// Locked objects (Edit > Lock/Unlock, lock button in the tree).
    /// Old files lack this field -> default empty.
    #[serde(default)]
    pub locked_objects: Vec<String>,
    /// Hidden objects (Edit > Hide/Unhide, eye button in the tree).
    /// Old files lack this field -> default empty.
    #[serde(default)]
    pub hidden_objects: Vec<String>,
    /// Local material library folder (Edit > Add to Local / Replace
    /// from Local Folder). Old files lack this field -> default
    /// None (use the default folder next to the project/executable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_folder: Option<String>,
    /// User-made scenes (Create New Scene in the left tree). Old files
    /// lack this field -> default empty.
    #[serde(default)]
    pub custom_scenes: Vec<crate::arunika_ui::CustomScene>,
    /// User-made layers ("+" button in the Layer header). Old files
    /// lack this field -> default empty.
    #[serde(default)]
    pub custom_layers: Vec<String>,
    /// Model objects -> user-made layer they were moved to (object name
    /// -> layer name). Old files lack this field -> empty.
    #[serde(default)]
    pub object_layers: std::collections::HashMap<String, String>,
    /// Gizmo coordinate system (World/Local, Scene menu). Old files
    /// lack this field -> default "World".
    #[serde(default = "default_coord_system_name")]
    pub coord_system: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraState>,
    // Phase 4 full scene/UI persistence fields (`#[serde(default)]` for legacy compatibility).
    #[serde(default)]
    pub cloud_on: bool,
    #[serde(default = "default_cumulus_kind")]
    pub cumulus_kind: String,
    #[serde(default = "default_cloud_amount")]
    pub cloud_amount: f32,
    #[serde(default)]
    pub mid_clouds: f32,
    #[serde(default = "default_cirrus")]
    pub cirrus: f32,
    #[serde(default = "default_random_seed")]
    pub random_seed: i32,
    #[serde(default = "default_aspect")]
    pub aspect: String,
    #[serde(default)]
    pub export_mat_id: bool,
    #[serde(default)]
    pub export_depth: bool,
    #[serde(default)]
    pub clips: Vec<TourWaypoint>,
    #[serde(default)]
    pub fly_mode: bool,
    #[serde(default = "default_movement_speed")]
    pub movement_speed: f32,
    #[serde(default)]
    pub vertical_shift: f32,
    #[serde(default)]
    pub tour_loop: bool,
    #[serde(default = "default_video_fps")]
    pub video_fps: u32,
    #[serde(default)]
    pub video_res_idx: usize,
    #[serde(default = "default_video_orbit_seconds")]
    pub video_orbit_seconds: f32,
    #[serde(default)]
    pub video_output: String,
    #[serde(default)]
    pub pano_resolution: crate::arunika_ui::PanoResolution,
    #[serde(default = "default_comp_grid")]
    pub comp_grid: String,
    // Phase 6 fields (`#[serde(default)]` for legacy compatibility).
    #[serde(default)]
    pub section_cut_enabled: bool,
    #[serde(default = "default_section_axis")]
    pub section_axis: u8,
    #[serde(default = "default_section_offset")]
    pub section_offset: f32,
    #[serde(default)]
    pub section_flip: bool,
    #[serde(default = "default_true")]
    pub section_show_plane: bool,
    #[serde(default = "default_one")]
    pub bounce_gi: f32,
}

fn default_section_axis() -> u8 {
    1
}
fn default_section_offset() -> f32 {
    0.55
}

fn default_cumulus_kind() -> String {
    "Cumulus".to_string()
}
fn default_cloud_amount() -> f32 {
    0.45
}
fn default_cirrus() -> f32 {
    0.05
}
fn default_random_seed() -> i32 {
    28
}
fn default_aspect() -> String {
    "Original".to_string()
}
fn default_movement_speed() -> f32 {
    5.0
}
fn default_video_fps() -> u32 {
    24
}
fn default_video_orbit_seconds() -> f32 {
    8.0
}
fn default_comp_grid() -> String {
    "Off".to_string()
}

fn default_tonemapping_name() -> String {
    "AgX".to_string()
}
fn default_shadow_quality_name() -> String {
    "On".to_string()
}
fn default_auto_exposure() -> bool {
    true
}
fn default_auto_exposure_max_boost() -> f32 {
    2.5
}
fn default_bloom_intensity() -> f32 {
    0.25
}
fn default_soft_shadows() -> bool {
    true
}
fn default_taa_enabled() -> bool {
    true
}
fn default_smaa_enabled() -> bool {
    false
}
fn default_ssr_enabled() -> bool {
    true
}
fn default_vsync_enabled() -> bool {
    true
}
fn default_caustics() -> bool {
    true
}
fn default_render_resolution_name() -> String {
    "Follow Window".to_string()
}
fn default_theme_mode_name() -> String {
    "Arunika".to_string()
}
fn default_render_res_custom() -> [u32; 2] {
    [1920, 1080]
}
fn default_display_mode_name() -> String {
    "Perspective".to_string()
}
fn default_render_mode_name() -> String {
    "Image".to_string()
}
fn default_render_quality_name() -> String {
    "Medium".to_string()
}
fn default_view_preset_name() -> String {
    "Balanced".to_string()
}
fn default_ground_brightness() -> f32 {
    1.0
}
fn default_vignette_intensity() -> f32 {
    0.5
}
fn default_vignette_radius() -> f32 {
    0.75
}
fn default_ca_intensity() -> f32 {
    0.02
}
fn default_distortion_intensity() -> f32 {
    0.05
}
fn default_dof_focal_distance() -> f32 {
    10.0
}
fn default_dof_aperture() -> f32 {
    2.8
}
fn default_ssao_radius() -> f32 {
    0.7285
}
fn default_ssao_quality() -> u8 {
    2
}
fn default_watermark_text() -> String {
    "Arunika Render".to_string()
}
fn default_watermark_opacity() -> f32 {
    0.5
}
fn default_grain_amount() -> f32 {
    0.05
}
fn default_half() -> f32 {
    0.5
}
fn default_mb_samples() -> u32 {
    1
}
fn default_tour_leg_seconds() -> f32 {
    3.0
}
fn default_ground() -> String {
    "Plain White".to_string()
}
fn default_shadow_brightness() -> f32 {
    1.0
}

fn default_env_intensity() -> f32 {
    1.0
}
fn default_sky_mode_name() -> String {
    "GeoSky".to_string()
}
fn default_custom_sky_color() -> [f32; 3] {
    [0.35, 0.55, 0.85]
}
fn default_fog_density() -> f32 {
    0.008
}

fn default_coord_system_name() -> String {
    "World".to_string()
}

/// Gizmo coordinate-system name for `.anka`.
pub fn coord_system_name(m: crate::arunika_ui::CoordSystem) -> &'static str {
    match m {
        crate::arunika_ui::CoordSystem::World => "World",
        crate::arunika_ui::CoordSystem::Local => "Local",
    }
}

/// Inverse of `coord_system_name`; unknown names -> World.
pub fn coord_system_from_name(name: &str) -> crate::arunika_ui::CoordSystem {
    match name {
        "Local" => crate::arunika_ui::CoordSystem::Local,
        _ => crate::arunika_ui::CoordSystem::World,
    }
}

/// Sky mode name for `.anka` (SkyMode does not derive Serialize).
pub fn sky_mode_name(mode: crate::arunika_ui::SkyMode) -> String {
    match mode {
        crate::arunika_ui::SkyMode::GeoSky => "GeoSky".to_string(),
        crate::arunika_ui::SkyMode::Custom => "Custom".to_string(),
        crate::arunika_ui::SkyMode::Hdri => "Hdri".to_string(),
    }
}

/// Sky mode from a name in `.anka` (unknown -> GeoSky).
pub fn sky_mode_from_name(name: &str) -> crate::arunika_ui::SkyMode {
    match name {
        "Custom" => crate::arunika_ui::SkyMode::Custom,
        "Hdri" => crate::arunika_ui::SkyMode::Hdri,
        _ => crate::arunika_ui::SkyMode::GeoSky,
    }
}
fn default_fov() -> f32 {
    60.0
}
fn default_focal() -> f32 {
    31.2
}
fn default_mouse_sensitivity() -> f32 {
    1.0
}

impl Default for ProjectFile {
    fn default() -> Self {
        Self {
            version: PROJECT_VERSION,
            model_path: None,
            sun: SunState::default(),
            exposure_ev: 0.0,
            bloom_intensity: default_bloom_intensity(),
            tonemapping: default_tonemapping_name(),
            agx_punchy: true,
            shadow_quality: default_shadow_quality_name(),
            auto_exposure: default_auto_exposure(),
            auto_exposure_max_boost: default_auto_exposure_max_boost(),
            shadow_brightness: default_shadow_brightness(),
            soft_shadows: default_soft_shadows(),
            taa_enabled: default_taa_enabled(),
            smaa_enabled: default_smaa_enabled(),
            ssr_enabled: default_ssr_enabled(),
            vsync_enabled: default_vsync_enabled(),
            render_resolution: default_render_resolution_name(),
            theme_mode: default_theme_mode_name(),
            render_res_custom: default_render_res_custom(),
            display_mode: default_display_mode_name(),
            render_mode: default_render_mode_name(),
            render_quality: default_render_quality_name(),
            view_preset: default_view_preset_name(),
            low_vram: false,
            denoise: false,
            vignette_enabled: false,
            vignette_intensity: default_vignette_intensity(),
            vignette_radius: default_vignette_radius(),
            ca_enabled: false,
            ca_intensity: default_ca_intensity(),
            distortion_enabled: false,
            distortion_intensity: default_distortion_intensity(),
            dof_enabled: false,
            dof_focal_distance: default_dof_focal_distance(),
            dof_aperture_f_stops: default_dof_aperture(),
            dof_bokeh: false,
            ssao_enabled: false,
            ssao_radius: default_ssao_radius(),
            ssao_quality: default_ssao_quality(),
            grain_enabled: false,
            grain_amount: default_grain_amount(),
            sharpen_enabled: false,
            sharpen_amount: default_half(),
            grade_enabled: false,
            grade_saturation: default_one(),
            grade_contrast: default_one(),
            render_exr: false,
            motion_blur_enabled: false,
            motion_blur_shutter: default_half(),
            motion_blur_samples: default_mb_samples(),
            transparent_bg: false,
            watermark_enabled: false,
            watermark_text: default_watermark_text(),
            watermark_opacity: default_watermark_opacity(),
            render_output_dir: None,
            tour_waypoints: Vec::new(),
            tour_leg_seconds: default_tour_leg_seconds(),
            ground: default_ground(),
            ground_brightness: default_ground_brightness(),
            env_intensity: 1.0,
            sky_mode: default_sky_mode_name(),
            custom_sky_color: default_custom_sky_color(),
            hdri_path: None,
            fog: false,
            fog_density: default_fog_density(),
            caustics: true,
            fov_h_deg: 60.0,
            focal_mm: 31.2,
            mouse_sensitivity: default_mouse_sensitivity(),
            hidden_layers: Vec::new(),
            materials: Vec::new(),
            lights: Vec::new(),
            custom_materials: Vec::new(),
            layer_materials: std::collections::HashMap::new(),
            object_moves: std::collections::HashMap::new(),
            groups: Vec::new(),
            locked_objects: Vec::new(),
            hidden_objects: Vec::new(),
            library_folder: None,
            custom_scenes: Vec::new(),
            custom_layers: Vec::new(),
            object_layers: std::collections::HashMap::new(),
            coord_system: default_coord_system_name(),
            camera: None,
            cloud_on: false,
            cumulus_kind: default_cumulus_kind(),
            cloud_amount: default_cloud_amount(),
            mid_clouds: 0.0,
            cirrus: default_cirrus(),
            random_seed: default_random_seed(),
            aspect: default_aspect(),
            export_mat_id: false,
            export_depth: false,
            clips: Vec::new(),
            fly_mode: false,
            movement_speed: default_movement_speed(),
            vertical_shift: 0.0,
            tour_loop: false,
            video_fps: default_video_fps(),
            video_res_idx: 0,
            video_orbit_seconds: default_video_orbit_seconds(),
            video_output: String::new(),
            pano_resolution: crate::arunika_ui::PanoResolution::R4K,
            comp_grid: default_comp_grid(),
            section_cut_enabled: false,
            section_axis: default_section_axis(),
            section_offset: default_section_offset(),
            section_flip: false,
            section_show_plane: true,
            bounce_gi: 1.0,
        }
    }
}

/// Tonemapping name as shown in the Effect ComboBox.
pub fn tonemapping_name(tm: Tonemapping) -> &'static str {
    match tm {
        Tonemapping::None => "None",
        Tonemapping::Reinhard => "Reinhard",
        Tonemapping::AcesFitted => "ACES Fitted",
        Tonemapping::AgX => "AgX",
        _ => "AgX",
    }
}

/// Inverse of `tonemapping_name`; unknown names -> AgX.
pub fn tonemapping_from_name(name: &str) -> Tonemapping {
    match name {
        "None" => Tonemapping::None,
        "Reinhard" => Tonemapping::Reinhard,
        "ACES Fitted" => Tonemapping::AcesFitted,
        "AgX" => Tonemapping::AgX,
        _ => Tonemapping::AgX,
    }
}

/// Shadow quality name as shown in the Effect section.
pub fn shadow_quality_name(q: crate::arunika_ui::ShadowQuality) -> &'static str {
    q.name()
}

/// Inverse of `shadow_quality_name`; unknown names -> On.
/// Old `.anka` migration (update 37, item 4): "Soft" -> Draft,
/// "Medium"/"High" -> On.
/// (update 38) "Medium" DELIBERATELY stays -> On: the
/// `ShadowQuality::Medium` only lives during a render job (tier
/// ladder) and must never enter user settings / .anka files
/// — if it is ever saved (save mid-render), the old file
/// still opens as On.
pub fn shadow_quality_from_name(name: &str) -> crate::arunika_ui::ShadowQuality {
    use crate::arunika_ui::ShadowQuality::*;
    match name {
        "Off" => Off,
        "Soft" => Draft,
        "Draft" => Draft,
        "On" => On,
        _ => On,
    }
}

/// Display mode name for `.anka` (the enum does not Serialize,
/// so it is stored as a string like tonemapping).
pub fn display_mode_name(m: DisplayMode) -> &'static str {
    match m {
        DisplayMode::Perspective => "Perspective",
        DisplayMode::TwoPoint => "TwoPoint",
        DisplayMode::Parallel => "Parallel",
        DisplayMode::Light => "Light",
        DisplayMode::Grid => "Grid",
    }
}

/// Inverse of `display_mode_name`; unknown names -> Perspective.
pub fn display_mode_from_name(name: &str) -> DisplayMode {
    match name {
        "TwoPoint" => DisplayMode::TwoPoint,
        "Parallel" => DisplayMode::Parallel,
        "Light" => DisplayMode::Light,
        "Grid" => DisplayMode::Grid,
        _ => DisplayMode::Perspective,
    }
}

/// Render resolution preset from the name in `.anka`; unknown names
/// -> Follow Window (old behavior).
pub fn render_resolution_from_name(name: &str) -> RenderResolution {
    match name {
        "720p (1280×720)" => RenderResolution::P720,
        "1080p (1920×1080)" => RenderResolution::P1080,
        "2K (2560×1440)" => RenderResolution::P2K,
        "4K (3840×2160)" => RenderResolution::P4K,
        "Custom…" => RenderResolution::Custom,
        _ => RenderResolution::FollowWindow,
    }
}

/// Render mode name for `.anka`.
pub fn render_mode_name(m: RenderMode) -> &'static str {
    match m {
        RenderMode::Image => "Image",
        RenderMode::Panorama => "Panorama",
        RenderMode::Video => "Video",
    }
}

/// Inverse of `render_mode_name`; unknown names -> Image.
pub fn render_mode_from_name(name: &str) -> RenderMode {
    match name {
        "Panorama" => RenderMode::Panorama,
        "Video" => RenderMode::Video,
        _ => RenderMode::Image,
    }
}

/// Render quality name for `.anka` (Draft / Medium / High / Ultra).
pub fn render_quality_name(q: RenderQuality) -> &'static str {
    q.name()
}

/// Collect the current viewer state into a project file.
pub fn collect(
    model_path: &Path,
    sun: &SunSettings,
    ui: &UiState,
    orbit: &OrbitState,
    mats: &[MatEntry],
) -> ProjectFile {
    ProjectFile {
        version: PROJECT_VERSION,
        model_path: if model_path.as_os_str().is_empty() {
            None
        } else {
            Some(model_path.display().to_string())
        },
        sun: SunState {
            azimuth_deg: sun.azimuth_deg,
            elevation_deg: sun.elevation_deg,
            intensity: sun.intensity,
            temperature_kelvin: sun.temperature_kelvin,
            north_offset_deg: ui.north_offset_deg,
        },
        exposure_ev: ui.exposure_ev,
        bloom_intensity: ui.bloom_intensity,
        tonemapping: tonemapping_name(ui.tonemapping).to_string(),
        agx_punchy: ui.agx_punchy,
        shadow_quality: shadow_quality_name(ui.shadow_quality).to_string(),
        auto_exposure: ui.auto_exposure,
        auto_exposure_max_boost: ui.auto_exposure_max_boost,
        shadow_brightness: ui.shadow_brightness,
        soft_shadows: ui.soft_shadows,
        taa_enabled: ui.taa_enabled,
        smaa_enabled: ui.smaa_enabled,
        ssr_enabled: ui.ssr_enabled,
        vsync_enabled: ui.vsync_enabled,
        render_resolution: render_resolution_name(ui.render_resolution).to_string(),
        theme_mode: ui.theme_mode.name().to_string(),
        render_res_custom: ui.render_res_custom,
        display_mode: display_mode_name(ui.display_mode).to_string(),
        render_mode: render_mode_name(ui.render_mode).to_string(),
        render_quality: render_quality_name(ui.render_quality).to_string(),
        view_preset: ui.view_preset.name().to_string(),
        low_vram: ui.low_vram,
        denoise: ui.denoise,
        vignette_enabled: ui.vignette_enabled,
        vignette_intensity: ui.vignette_intensity,
        vignette_radius: ui.vignette_radius,
        ca_enabled: ui.ca_enabled,
        ca_intensity: ui.ca_intensity,
        distortion_enabled: ui.distortion_enabled,
        distortion_intensity: ui.distortion_intensity,
        dof_enabled: ui.dof_enabled,
        dof_focal_distance: ui.dof_focal_distance,
        dof_aperture_f_stops: ui.dof_aperture_f_stops,
        dof_bokeh: ui.dof_bokeh,
        ssao_enabled: ui.ssao_enabled,
        ssao_radius: ui.ssao_radius,
        ssao_quality: ui.ssao_quality,
        grain_enabled: ui.grain_enabled,
        grain_amount: ui.grain_amount,
        sharpen_enabled: ui.sharpen_enabled,
        sharpen_amount: ui.sharpen_amount,
        grade_enabled: ui.grade_enabled,
        grade_saturation: ui.grade_saturation,
        grade_contrast: ui.grade_contrast,
        render_exr: ui.render_exr,
        motion_blur_enabled: ui.motion_blur_enabled,
        motion_blur_shutter: ui.motion_blur_shutter,
        motion_blur_samples: ui.motion_blur_samples,
        transparent_bg: ui.transparent_bg,
        watermark_enabled: ui.watermark_enabled,
        watermark_text: ui.watermark_text.clone(),
        watermark_opacity: ui.watermark_opacity,
        render_output_dir: ui
            .render_output_dir
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        tour_waypoints: ui.tour_waypoints.clone(),
        tour_leg_seconds: ui.tour_leg_seconds,
        ground: ui.ground_kind.label().to_string(),
        ground_brightness: ui.ground_brightness,
        env_intensity: ui.env_intensity,
        sky_mode: sky_mode_name(ui.sky_mode),
        custom_sky_color: ui.custom_sky_color,
        hdri_path: ui
            .hdri_path
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        fog: ui.fog,
        fog_density: ui.fog_density,
        caustics: ui.caustics,
        fov_h_deg: ui.fov_h_deg,
        focal_mm: ui.focal_mm,
        mouse_sensitivity: ui.mouse_sensitivity,
        hidden_layers: ui.hidden_layers.clone(),
        materials: mats
            .iter()
            .map(|e| MaterialOverride {
                name: e.name.clone(),
                albedo: e.albedo,
                roughness: e.roughness,
                opacity: e.opacity,
                metallic: e.metallic,
                transmission: e.transmission,
                subsurface: e.subsurface,
                alpha_mask: e.alpha_mask,
                clearcoat: e.clearcoat,
                ior: e.ior,
                thickness: e.thickness,
                attenuation_color: e.attenuation_color,
                attenuation_distance: e.attenuation_distance,
                anisotropy_strength: e.anisotropy_strength,
                anisotropy_rotation_deg: e.anisotropy_rotation_deg,
                specular_tint: e.specular_tint,
                double_sided: e.double_sided,
                unlit: e.unlit,
                parallax_scale: e.parallax_scale,
                normal: e.normal,
                specular: e.specular,
                ao: e.ao,
                rough_strength: e.rough_strength,
                metal_strength: e.metal_strength,
                normal_on: e.normal_on,
                normal_flip_y: e.normal_flip_y,
                rough_on: e.rough_on,
                metal_on: e.metal_on,
                ao_on: e.ao_on,
                depth_on: e.depth_on,
                depth_invert: e.depth_invert,
                base_map: e.base_map_path.clone(),
                normal_map: e.normal_map_path.clone(),
                rough_map: e.rough_map_path.clone(),
                metal_map: e.metal_map_path.clone(),
                ao_map: e.ao_map_path.clone(),
                depth_map: e.depth_map_path.clone(),
                normal_auto: e.normal_auto,
                rough_auto: e.rough_auto,
                ao_auto: e.ao_auto,
                depth_auto: e.depth_auto,
                emissive: e.emissive,
                emissive_intensity: e.emissive_intensity,
                emissive_range: e.emissive_range,
                emissive_light_only: e.emissive_light_only,
                emissive_fixture_visible: e.emissive_fixture_visible,
                emissive_cast_shadow: e.emissive_cast_shadow,
                emissive_color: e.emissive_color,
                cast_shadow: e.cast_shadow,
                uv_stretch: e.uv_stretch,
                uv_offset: e.uv_offset,
                uv_rotate_deg: e.uv_rotate_deg,
                tex_scale: e.tex_scale,
                tex_rot_deg: e.tex_rot_deg,
                uv_flip_h: e.uv_flip_h,
                uv_flip_v: e.uv_flip_v,
                triplanar_uv: e.triplanar_uv,
                edge_bevel_mm: e.edge_bevel_mm,
                template: e.template.clone(),
                arch_preset: e.arch_preset.clone(),
            })
            .collect(),
        lights: ui
            .added_lights
            .iter()
            .map(|l| l.state.clone())
            .collect(),
        custom_materials: ui.custom_materials.clone(),
        layer_materials: ui.layer_material.clone(),
        object_moves: ui.object_moves.clone(),
        groups: ui
            .groups
            .iter()
            .map(|g| ObjectGroup {
                name: g.name.clone(),
                members: g.members.clone(),
                transform: g.transform.clone(),
            })
            .collect(),
        locked_objects: ui.locked_objects.iter().cloned().collect(),
        hidden_objects: ui.hidden_objects.iter().cloned().collect(),
        library_folder: ui
            .library_folder
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        custom_scenes: ui.custom_scenes.clone(),
        custom_layers: ui.custom_layers.clone(),
        object_layers: ui.object_layers.clone(),
        coord_system: coord_system_name(ui.coord_system).to_string(),
        camera: Some(CameraState {
            target: [orbit.target.x, orbit.target.y, orbit.target.z],
            yaw: orbit.yaw,
            pitch: orbit.pitch,
            distance: orbit.distance,
        }),
        cloud_on: ui.cloud_on,
        cumulus_kind: ui.cumulus_kind.clone(),
        cloud_amount: ui.cloud_amount,
        mid_clouds: ui.mid_clouds,
        cirrus: ui.cirrus,
        random_seed: ui.random_seed,
        aspect: crate::arunika_ui::aspect_ratio_name(ui.aspect).to_string(),
        export_mat_id: ui.export_mat_id,
        export_depth: ui.export_depth,
        clips: ui.clips.clone(),
        fly_mode: ui.fly_mode,
        movement_speed: ui.movement_speed,
        vertical_shift: ui.vertical_shift,
        tour_loop: ui.tour_loop,
        video_fps: ui.video_fps,
        video_res_idx: ui.video_res_idx,
        video_orbit_seconds: ui.video_orbit_seconds,
        video_output: ui.video_output.clone(),
        pano_resolution: ui.pano_resolution,
        comp_grid: ui.comp_grid.name().to_string(),
        section_cut_enabled: ui.section_cut_enabled,
        section_axis: ui.section_axis,
        section_offset: ui.section_offset,
        section_flip: ui.section_flip,
        section_show_plane: ui.section_show_plane,
        bounce_gi: ui.bounce_gi,
    }
}

/// Default sidecar `.anka` project path next to a model file (e.g., `villa.skp` -> `villa.anka`).
pub fn sidecar_project_path(model_path: &Path) -> Option<PathBuf> {
    if model_path.as_os_str().is_empty() {
        return None;
    }
    let stem = model_path.file_stem()?.to_str()?;
    if stem.is_empty() {
        return None;
    }
    Some(model_path.with_extension("anka"))
}

pub fn model_paths_equal(a: &Path, b: &Path) -> bool {
    if a.as_os_str().is_empty() || b.as_os_str().is_empty() {
        return false;
    }
    let norm = |p: &Path| -> String {
        let resolved = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        resolved
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

/// Find the newest existing saved `.anka` configuration for a `.skp` / `.obj` / `.glb` file
/// across `<model_dir>/<model_stem>.anka`, `<model_dir>/<model_stem>.autosave.anka`, and
/// any matching entry in `recent_projects` whose `model_path` matches `model_path`.
pub fn find_saved_config_for_model(model_path: &Path, recent_projects: &[PathBuf]) -> Option<PathBuf> {
    if model_path.as_os_str().is_empty() {
        return None;
    }
    let mut candidates: Vec<(PathBuf, u8, f64)> = Vec::new();
    let mtime_secs = |p: &Path| -> f64 {
        std::fs::metadata(p)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    };
    let mut push_unique = |p: PathBuf, priority: u8| {
        if !p.is_file() {
            return;
        }
        if let Some(existing) = candidates.iter_mut().find(|(ep, _, _)| model_paths_equal(ep, &p)) {
            existing.1 = existing.1.max(priority);
            return;
        }
        let mt = mtime_secs(&p);
        candidates.push((p, priority, mt));
    };

    if let Some(sidecar) = sidecar_project_path(model_path) {
        push_unique(sidecar, 2);
    }
    let auto = crate::autosave::autosave_target_path(model_path);
    push_unique(auto, 1);

    for recent in recent_projects {
        if !recent.is_file() {
            continue;
        }
        if let Ok(proj) = load_from(recent) {
            if let Some(ref mp) = proj.model_path {
                if model_paths_equal(Path::new(mp), model_path) {
                    push_unique(recent.clone(), 0);
                }
            }
        }
    }

    candidates.sort_by(|a, b| {
        if (b.2 - a.2).abs() >= 1.0 {
            b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)
        } else {
            b.1.cmp(&a.1)
        }
    });
    candidates.into_iter().next().map(|(p, _, _)| p)
}

/// Apply the project file to the viewer. Called after the model finishes
/// loading (and after `apply_file_sun`, so the project sun
/// wins over the sun from the .skp file). Material overrides whose
/// names are not in the model are ignored.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    proj: &ProjectFile,
    sun: &mut SunSettings,
    ui: &mut UiState,
    orbit: &mut OrbitState,
    mats: &mut [MatEntry],
    std_mats: &mut Assets<StandardMaterial>,
    meshes: &mut Assets<Mesh>,
    commands: &mut Commands,
) {
    apply_inner(proj, sun, ui, orbit, mats, std_mats, meshes, commands, false, false);
}

/// Apply a saved `.anka` configuration onto an active SketchUp Live Sync session,
/// optionally keeping the live synced camera and preserving SketchUp-synced lights.
#[allow(clippy::too_many_arguments)]
pub fn apply_for_live_sync(
    proj: &ProjectFile,
    sun: &mut SunSettings,
    ui: &mut UiState,
    orbit: &mut OrbitState,
    mats: &mut [MatEntry],
    std_mats: &mut Assets<StandardMaterial>,
    meshes: &mut Assets<Mesh>,
    commands: &mut Commands,
    preserve_live_camera: bool,
) {
    apply_inner(
        proj,
        sun,
        ui,
        orbit,
        mats,
        std_mats,
        meshes,
        commands,
        preserve_live_camera,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
fn apply_inner(
    proj: &ProjectFile,
    sun: &mut SunSettings,
    ui: &mut UiState,
    orbit: &mut OrbitState,
    mats: &mut [MatEntry],
    std_mats: &mut Assets<StandardMaterial>,
    meshes: &mut Assets<Mesh>,
    commands: &mut Commands,
    preserve_live_camera: bool,
    preserve_live_lights: bool,
) {
    // Edit history belongs to the previous session — its snapshots point to
    // materials/lights that no longer exist.
    ui.undo_stack.clear();
    ui.redo_stack.clear();
    ui.lights_restore = None;
    ui.pending_selected_material = None;
    sun.azimuth_deg = proj.sun.azimuth_deg;
    sun.elevation_deg = proj.sun.elevation_deg;
    sun.intensity = proj.sun.intensity;
    sun.temperature_kelvin = proj.sun.temperature_kelvin;
    ui.north_offset_deg = proj.sun.north_offset_deg;
    ui.exposure_ev = proj.exposure_ev;
    ui.bloom_intensity = proj.bloom_intensity;
    ui.tonemapping = tonemapping_from_name(&proj.tonemapping);
    ui.agx_punchy = proj.agx_punchy;
    ui.shadow_quality = shadow_quality_from_name(&proj.shadow_quality);
    ui.auto_exposure = proj.auto_exposure;
    ui.auto_exposure_max_boost = proj.auto_exposure_max_boost;
    ui.shadow_brightness = proj.shadow_brightness;
    ui.soft_shadows = proj.soft_shadows;
    // (update 35, item 1a/1b) TAA forced on, SMAA forced off —
    // stored values in old `.anka` files (`proj.taa_enabled` /
    // `proj.smaa_enabled`) are ignored (file compat only); the
    // `ssr_enabled` field is still read as-is (compat) but the logic
    // no longer uses it (SSR is automatic per quality).
    ui.taa_enabled = true;
    ui.smaa_enabled = false;
    ui.ssr_enabled = proj.ssr_enabled;
    ui.vsync_enabled = proj.vsync_enabled;
    ui.render_resolution = render_resolution_from_name(&proj.render_resolution);
    ui.theme_mode = crate::ui_theme::ThemeMode::from_name(&proj.theme_mode);
    ui.render_res_custom = proj.render_res_custom;
    ui.display_mode = display_mode_from_name(&proj.display_mode);
    // prev_display is DELIBERATELY not synced: projection sync
    // (ui_panel) detects the mode change and rebuilds the
    // projection once — a Parallel project must really become
    // orthographic when opened.
    ui.render_mode = render_mode_from_name(&proj.render_mode);
    ui.render_quality = crate::arunika_ui::render_quality_from_name(&proj.render_quality);
    ui.view_preset = crate::arunika_ui::view_preset_from_name(&proj.view_preset);
    ui.low_vram = proj.low_vram;
    ui.denoise = proj.denoise;
    // (update 34, item 2): the `.anka` value = the user's saved
    // choice — the Denoise/Sharpen toggles from this file are explicit,
    // so quality defaults must not override them.
    ui.denoise_explicit = true;
    ui.sharpen_explicit = true;
    ui.vignette_enabled = proj.vignette_enabled;
    ui.vignette_intensity = proj.vignette_intensity;
    ui.vignette_radius = proj.vignette_radius;
    ui.ca_enabled = proj.ca_enabled;
    ui.ca_intensity = proj.ca_intensity;
    ui.distortion_enabled = proj.distortion_enabled;
    ui.distortion_intensity = proj.distortion_intensity;
    ui.dof_enabled = proj.dof_enabled;
    ui.dof_focal_distance = proj.dof_focal_distance;
    ui.dof_aperture_f_stops = proj.dof_aperture_f_stops;
    ui.dof_bokeh = proj.dof_bokeh;
    ui.ssao_enabled = proj.ssao_enabled;
    ui.ssao_radius = proj.ssao_radius;
    ui.ssao_quality = proj.ssao_quality;
    ui.grain_enabled = proj.grain_enabled;
    ui.grain_amount = proj.grain_amount;
    ui.sharpen_enabled = proj.sharpen_enabled;
    ui.sharpen_amount = proj.sharpen_amount;
    ui.grade_enabled = proj.grade_enabled;
    ui.grade_saturation = proj.grade_saturation;
    ui.grade_contrast = proj.grade_contrast;
    ui.render_exr = proj.render_exr;
    ui.motion_blur_enabled = proj.motion_blur_enabled;
    ui.motion_blur_shutter = proj.motion_blur_shutter;
    ui.motion_blur_samples = proj.motion_blur_samples;
    ui.transparent_bg = proj.transparent_bg;
    ui.watermark_enabled = proj.watermark_enabled;
    ui.watermark_text = proj.watermark_text.clone();
    ui.watermark_opacity = proj.watermark_opacity;
    ui.render_output_dir = proj.render_output_dir.as_ref().map(std::path::PathBuf::from);
    ui.tour_waypoints = proj.tour_waypoints.clone();
    ui.tour_leg_seconds = proj.tour_leg_seconds;
    ui.object_moves = proj.object_moves.clone();
    ui.groups = proj
        .groups
        .iter()
        .map(|g| crate::arunika_ui::GroupState {
            name: g.name.clone(),
            members: g.members.clone(),
            transform: g.transform.clone(),
            entity: None,
        })
        .collect();
    ui.group_counter = ui
        .groups
        .iter()
        .filter_map(|g| g.name.strip_prefix("Group ").and_then(|n| n.parse::<usize>().ok()))
        .max()
        .unwrap_or(0);
    ui.locked_objects = proj.locked_objects.iter().cloned().collect();
    ui.hidden_objects = proj.hidden_objects.iter().cloned().collect();
    ui.library_folder = proj
        .library_folder
        .as_ref()
        .map(std::path::PathBuf::from);
    ui.custom_scenes = proj.custom_scenes.clone();
    ui.custom_scene_counter = ui
        .custom_scenes
        .iter()
        .filter_map(|c| c.name.strip_prefix("Scene ").and_then(|n| n.parse::<usize>().ok()))
        .max()
        .unwrap_or(0);
    ui.selected_custom_scene = None;
    ui.custom_scene_request = None;
    ui.custom_layers = proj.custom_layers.clone();
    ui.custom_layer_counter = ui
        .custom_layers
        .iter()
        .filter_map(|l| l.strip_prefix("Layer ").and_then(|n| n.parse::<usize>().ok()))
        .max()
        .unwrap_or(0);
    ui.object_layers = proj.object_layers.clone();
    ui.coord_system = coord_system_from_name(&proj.coord_system);
    ui.groups_restore = true;
    ui.tour_playing = false;
    ui.tour_index = 0;
    ui.tour_t = 0.0;
    ui.tour_loop = proj.tour_loop;
    ui.clips = proj.clips.clone();
    ui.cloud_on = proj.cloud_on;
    ui.cumulus_kind = proj.cumulus_kind.clone();
    ui.cloud_amount = proj.cloud_amount.clamp(0.0, 1.0);
    ui.mid_clouds = proj.mid_clouds.clamp(0.0, 1.0);
    ui.cirrus = proj.cirrus.clamp(0.0, 1.0);
    ui.random_seed = proj.random_seed;
    ui.aspect = crate::arunika_ui::aspect_ratio_from_name(&proj.aspect);
    ui.export_mat_id = proj.export_mat_id;
    ui.export_depth = proj.export_depth;
    ui.fly_mode = proj.fly_mode;
    ui.movement_speed = proj.movement_speed.clamp(0.5, 50.0);
    ui.vertical_shift = proj.vertical_shift.clamp(-0.5, 0.5);
    ui.video_fps = proj.video_fps.max(1);
    ui.video_res_idx = proj.video_res_idx.min(1);
    ui.video_orbit_seconds = proj.video_orbit_seconds.max(1.0);
    ui.video_output = proj.video_output.clone();
    ui.pano_resolution = proj.pano_resolution;
    ui.comp_grid = crate::arunika_ui::CompositionGrid::from_name(&proj.comp_grid);
    ui.section_cut_enabled = proj.section_cut_enabled;
    ui.section_axis = proj.section_axis.min(2);
    ui.section_offset = proj.section_offset.clamp(0.0, 1.0);
    ui.section_flip = proj.section_flip;
    ui.section_show_plane = proj.section_show_plane;
    ui.section_cut_dirty = true;
    ui.bounce_gi = proj.bounce_gi.clamp(0.0, 2.0);
    ui.ground_kind = crate::arunika_ui::GroundKind::from_label(&proj.ground);
    ui.ground_brightness = proj.ground_brightness.clamp(0.5, 2.0);
    // A running boost is reset — a new project is detected
    // again from 0 (the model is reloaded too, in the Done branch).
    ui.auto_boost = 0.0;
    ui.auto_enclosed = false;
    ui.auto_recheck = 1.0;
    ui.env_intensity = proj.env_intensity;
    ui.sky_mode = sky_mode_from_name(&proj.sky_mode);
    ui.custom_sky_color = proj.custom_sky_color;
    ui.hdri_path = proj.hdri_path.as_ref().map(std::path::PathBuf::from);
    ui.hdri_reload = ui.sky_mode == crate::arunika_ui::SkyMode::Hdri && ui.hdri_path.is_some();
    ui.fog = proj.fog;
    ui.fog_density = proj.fog_density;
    ui.caustics = proj.caustics;
    ui.fov_h_deg = proj.fov_h_deg;
    ui.focal_mm = proj.focal_mm;
    ui.mouse_sensitivity = proj.mouse_sensitivity;
    ui.hidden_layers = proj.hidden_layers.clone();
    // Sun time/label from the .skp file no longer apply — this
    // project stores its own settings.
    ui.sun_file_time = None;
    ui.sun_file_label = None;
    if !preserve_live_camera {
        if let Some(cam) = &proj.camera {
            orbit.target = Vec3::new(cam.target[0], cam.target[1], cam.target[2]);
            orbit.yaw = cam.yaw;
            orbit.pitch = cam.pitch;
            orbit.distance = cam.distance;
            orbit.home = (orbit.target, cam.yaw, cam.pitch, cam.distance);
        }
    }
    for ov in &proj.materials {
        let Some(entry) = mats.iter_mut().find(|e| e.name == ov.name) else {
            continue;
        };
        entry.albedo = ov.albedo;
        entry.roughness = ov.roughness;
        entry.opacity = ov.opacity;
        entry.metallic = ov.metallic;
        entry.transmission = ov.transmission;
        entry.subsurface = ov.subsurface;
        entry.alpha_mask = ov.alpha_mask;
        entry.clearcoat = ov.clearcoat;
        entry.ior = ov.ior;
        entry.thickness = ov.thickness;
        entry.attenuation_color = ov.attenuation_color;
        entry.attenuation_distance = ov.attenuation_distance;
        entry.anisotropy_strength = ov.anisotropy_strength;
        entry.anisotropy_rotation_deg = ov.anisotropy_rotation_deg;
        entry.specular_tint = ov.specular_tint;
        entry.double_sided = ov.double_sided;
        entry.unlit = ov.unlit;
        entry.parallax_scale = ov.parallax_scale;
        entry.normal = ov.normal;
        entry.specular = ov.specular;
        entry.ao = ov.ao;
        entry.rough_strength = ov.rough_strength;
        entry.metal_strength = ov.metal_strength;
        entry.normal_on = ov.normal_on;
        entry.normal_flip_y = ov.normal_flip_y;
        entry.rough_on = ov.rough_on;
        entry.metal_on = ov.metal_on;
        entry.ao_on = ov.ao_on;
        entry.depth_on = ov.depth_on;
        entry.depth_invert = ov.depth_invert;
        entry.depth_invert_applied = false;
        entry.metal_rough_dirty = true;
        // User-picked maps: their paths are recorded, and their files are reloaded
        // by `sync_map_strengths` (it has access to
        // Assets<Image> — apply does not).
        entry.base_map_path = ov.base_map.clone();
        entry.normal_map_path = ov.normal_map.clone();
        entry.rough_map_path = ov.rough_map.clone();
        entry.metal_map_path = ov.metal_map.clone();
        entry.ao_map_path = ov.ao_map.clone();
        entry.depth_map_path = ov.depth_map.clone();
        entry.normal_auto = ov.normal_auto;
        entry.rough_auto = ov.rough_auto;
        entry.ao_auto = ov.ao_auto;
        entry.depth_auto = ov.depth_auto;
        entry.maps_pending = ov.base_map.is_some()
            || ov.normal_map.is_some()
            || ov.rough_map.is_some()
            || ov.metal_map.is_some()
            || ov.ao_map.is_some()
            || ov.depth_map.is_some();
        entry.emissive = ov.emissive;
        entry.emissive_intensity = ov.emissive_intensity;
        entry.emissive_range = ov.emissive_range;
        entry.emissive_light_only = ov.emissive_light_only;
        entry.emissive_fixture_visible = ov.emissive_fixture_visible;
        entry.emissive_cast_shadow = ov.emissive_cast_shadow;
        entry.emissive_color = ov.emissive_color;
        entry.cast_shadow = ov.cast_shadow;
        entry.uv_stretch = ov.uv_stretch;
        entry.uv_offset = ov.uv_offset;
        entry.uv_rotate_deg = ov.uv_rotate_deg;
        entry.tex_scale = ov.tex_scale;
        entry.tex_rot_deg = ov.tex_rot_deg;
        entry.uv_flip_h = ov.uv_flip_h;
        entry.uv_flip_v = ov.uv_flip_v;
        entry.triplanar_uv = ov.triplanar_uv;
        entry.edge_bevel_mm = ov.edge_bevel_mm;
        entry.template = ov.template.clone();
        entry.arch_preset = ov.arch_preset.clone();
        entry.user_edited = true;
        apply_material(entry, std_mats);
        apply_uvs(entry, meshes);
        for part in &entry.parts {
            if entry.cast_shadow {
                commands.entity(part.entity).remove::<NotShadowCaster>();
            } else {
                commands.entity(part.entity).insert(NotShadowCaster);
            }
        }
    }
    // Custom materials + material-to-layer assignments: stored in
    // UiState. Entries for custom materials were already created by `build_model`
    // (the Done branch restores this field BEFORE building the model);
    // here it is enough to make sure the values match the project file.
    // `layer_material_applied` is kept in sync so the sync system does not
    // re-group meshes that are already grouped correctly.
    ui.custom_materials = proj.custom_materials.clone();
    ui.layer_material = proj.layer_materials.clone();
    ui.layer_material_applied = proj.layer_materials.clone();
    // Artificial lights: preserve live-synced SketchUp lights during Live Sync auto-load,
    // or rebuild all manual lights when opening a project file directly.
    if preserve_live_lights {
        for idx in (0..ui.added_lights.len()).rev() {
            if ui.added_lights[idx].state.live_sync_key.is_none() {
                crate::lights::despawn_light(commands, &mut ui.added_lights, idx);
            }
        }
        for st in &proj.lights {
            if st.live_sync_key.is_none() {
                crate::lights::spawn_light(commands, meshes, std_mats, &mut ui.added_lights, st.clone());
            }
        }
    } else {
        crate::lights::clear_lights(commands, &mut ui.added_lights);
        for st in &proj.lights {
            crate::lights::spawn_light(commands, meshes, std_mats, &mut ui.added_lights, st.clone());
        }
    }
    ui.selected_light = None;
}

/// Write the project file (tidy JSON). Called after `backup_versions`
/// when overwriting an existing file.
pub fn save_to(path: &Path, proj: &ProjectFile) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(proj)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

/// Read a project file and resolve any relative portable asset paths against its folder.
pub fn load_from(path: &Path) -> Result<ProjectFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Could not be read: {e}"))?;
    let mut proj: ProjectFile =
        serde_json::from_str(&text).map_err(|e| format!("Project file is damaged: {e}"))?;
    resolve_portable_paths(path, &mut proj);
    Ok(proj)
}

/// Package all referenced external files (model, HDRI, custom scatter asset,
/// material texture maps, and custom `.ies` files) into `<stem>_assets/` next
/// to `project_path` and rewrite paths cleanly to relative paths.
pub fn bundle_portable_project(project_path: &Path, proj: &mut ProjectFile) -> Result<usize, String> {
    let parent = project_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = project_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "project".to_string());
    let rel_dir = format!("{stem}_assets");
    let assets_dir = parent.join(&rel_dir);
    std::fs::create_dir_all(&assets_dir)
        .map_err(|e| format!("Could not create bundle folder {}: {e}", assets_dir.display()))?;

    let mut copied: std::collections::HashMap<PathBuf, String> = std::collections::HashMap::new();
    let mut used_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut bundle_count = 0usize;

    let mut copy_asset = |raw: &mut Option<String>| {
        let Some(p_str) = raw.as_ref().filter(|s| !s.trim().is_empty()).cloned() else {
            return;
        };
        let src = {
            let p = PathBuf::from(&p_str);
            if p.is_absolute() {
                p
            } else {
                parent.join(&p)
            }
        };
        if !src.is_file() {
            return;
        }
        let key = std::fs::canonicalize(&src).unwrap_or_else(|_| src.clone());
        if let Some(existing_rel) = copied.get(&key) {
            *raw = Some(existing_rel.clone());
            return;
        }
        let orig_name = src
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "asset.bin".to_string());
        let mut fname = orig_name.clone();
        if used_names.contains(&fname) {
            let s_stem = Path::new(&orig_name)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "asset".to_string());
            let ext = Path::new(&orig_name)
                .extension()
                .map(|s| format!(".{}", s.to_string_lossy()))
                .unwrap_or_default();
            let mut n = 2usize;
            while used_names.contains(&format!("{s_stem}_{n}{ext}")) {
                n += 1;
            }
            fname = format!("{s_stem}_{n}{ext}");
        }
        used_names.insert(fname.clone());
        let dest = assets_dir.join(&fname);
        if std::fs::copy(&src, &dest).is_ok() {
            let rel = format!("{rel_dir}/{fname}");
            copied.insert(key, rel.clone());
            *raw = Some(rel);
            bundle_count += 1;
        }
    };

    copy_asset(&mut proj.model_path);
    copy_asset(&mut proj.hdri_path);
    for m in proj.materials.iter_mut().chain(proj.custom_materials.iter_mut()) {
        copy_asset(&mut m.base_map);
        copy_asset(&mut m.normal_map);
        copy_asset(&mut m.rough_map);
        copy_asset(&mut m.metal_map);
        copy_asset(&mut m.ao_map);
        copy_asset(&mut m.depth_map);
    }
    for l in &mut proj.lights {
        if let Some(spec) = l.ies_profile.as_ref() {
            if !spec.starts_with("preset:") {
                let mut tmp = Some(spec.clone());
                copy_asset(&mut tmp);
                l.ies_profile = tmp;
            }
        }
    }
    Ok(bundle_count)
}

/// Resolve relative paths stored in a `.anka` project against its directory when present on disk.
pub fn resolve_portable_paths(project_path: &Path, proj: &mut ProjectFile) {
    let Some(parent) = project_path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return;
    };
    let resolve_opt = |opt: &mut Option<String>| {
        let Some(p_str) = opt.as_ref().filter(|s| !s.trim().is_empty()) else {
            return;
        };
        let p = Path::new(p_str);
        if !p.is_absolute() {
            let candidate = parent.join(p);
            if candidate.exists() {
                *opt = Some(candidate.to_string_lossy().to_string());
            }
        }
    };
    resolve_opt(&mut proj.model_path);
    resolve_opt(&mut proj.hdri_path);
    for m in proj.materials.iter_mut().chain(proj.custom_materials.iter_mut()) {
        resolve_opt(&mut m.base_map);
        resolve_opt(&mut m.normal_map);
        resolve_opt(&mut m.rough_map);
        resolve_opt(&mut m.metal_map);
        resolve_opt(&mut m.ao_map);
        resolve_opt(&mut m.depth_map);
    }
    for l in &mut proj.lights {
        if let Some(spec) = l.ies_profile.as_ref() {
            if !spec.starts_with("preset:") {
                let mut tmp = Some(spec.clone());
                resolve_opt(&mut tmp);
                l.ies_profile = tmp;
            }
        }
    }
}

/// Version backup file name: `<stem>.2026-11-23-201500.anka`.
fn version_name(stem: &str, unix_secs: u64) -> String {
    let (y, mo, d, h, mi, s) = arunika_core::civil_from_unix(unix_secs);
    format!("{stem}.{y:04}-{mo:02}-{d:02}-{h:02}{mi:02}{s:02}.anka")
}

fn versions_dir(project_path: &Path) -> PathBuf {
    project_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("versions")
}

/// Copy the current project contents (before overwriting) into the
/// `versions/` folder next to the project file, then discard old backups until
/// `MAX_VERSIONS` remain. No old file = no backup.
pub fn backup_versions(project_path: &Path) -> std::io::Result<()> {
    if !project_path.exists() {
        return Ok(());
    }
    let dir = versions_dir(project_path);
    std::fs::create_dir_all(&dir)?;
    let stem = project_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "project".to_string());
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let dest = dir.join(version_name(&stem, now));
    std::fs::copy(project_path, &dest)?;
    // Drop the oldest.
    let mut versions = list_versions(project_path);
    while versions.len() > MAX_VERSIONS {
        if let Some(old) = versions.pop() {
            let _ = std::fs::remove_file(old);
        }
    }
    Ok(())
}

/// List version backups, newest first, at most `MAX_VERSIONS`.
pub fn list_versions(project_path: &Path) -> Vec<PathBuf> {
    let dir = versions_dir(project_path);
    let stem = project_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let prefix = format!("{stem}.");
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension().map(|e| e == "anka").unwrap_or(false)
                && p.file_name()
                    .map(|n| n.to_string_lossy().starts_with(&prefix))
                    .unwrap_or(false)
        })
        .collect();
    // Names contain an ISO timestamp, so lexical order = chronological order.
    out.sort();
    out.reverse();
    out.truncate(MAX_VERSIONS);
    out
}

fn app_data_dir_base() -> Option<PathBuf> {
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.trim().is_empty() {
            return Some(PathBuf::from(appdata).join("ArunikaRender"));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg).join("ArunikaRender"));
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        if !home.trim().is_empty() {
            return Some(PathBuf::from(home).join(".config").join("ArunikaRender"));
        }
    }
    None
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ViewerPreferences {
    pub show_control_guide_on_launch: bool,
}

impl Default for ViewerPreferences {
    fn default() -> Self {
        Self {
            show_control_guide_on_launch: true,
        }
    }
}

pub fn preferences_file() -> PathBuf {
    app_data_dir_base()
        .map(|d| d.join("preferences.json"))
        .unwrap_or_else(|| PathBuf::from("arunika_preferences.json"))
}

pub fn load_viewer_preferences_from(path: &Path) -> ViewerPreferences {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return ViewerPreferences::default();
    };
    serde_json::from_str::<ViewerPreferences>(&raw).unwrap_or_default()
}

pub fn save_viewer_preferences_to(path: &Path, prefs: &ViewerPreferences) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if let Ok(json) = serde_json::to_string_pretty(prefs) {
        let _ = std::fs::write(path, json);
    }
}

pub fn load_viewer_preferences() -> ViewerPreferences {
    load_viewer_preferences_from(&preferences_file())
}

pub fn save_viewer_preferences(prefs: &ViewerPreferences) {
    save_viewer_preferences_to(&preferences_file(), prefs);
}

/// Add a path to the Recent list (newest first, no duplicates,
/// max 8).
fn recent_projects_file() -> PathBuf {
    app_data_dir_base()
        .map(|d| d.join("recent_projects.json"))
        .unwrap_or_else(|| PathBuf::from("arunika_recent_projects.json"))
}

pub fn load_recent_projects() -> Vec<PathBuf> {
    let path = recent_projects_file();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let list: Vec<String> = serde_json::from_str(&raw).unwrap_or_default();
    list.into_iter()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .take(8)
        .collect()
}

pub fn save_recent_projects(recent: &[PathBuf]) {
    let path = recent_projects_file();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let strings: Vec<String> = recent
        .iter()
        .take(8)
        .map(|p| p.to_string_lossy().to_string())
        .collect();
    if let Ok(json) = serde_json::to_string_pretty(&strings) {
        let _ = std::fs::write(&path, json);
    }
}

pub fn push_recent(recent: &mut Vec<PathBuf>, path: &Path) {
    recent.retain(|p| p != path);
    recent.insert(0, path.to_path_buf());
    recent.truncate(8);
    #[cfg(not(test))]
    save_recent_projects(recent);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ProjectFile {
        let mut p = ProjectFile::default();
        p.model_path = Some("C:/model/SD-02.skp".to_string());
        p.sun.azimuth_deg = 50.0;
        p.sun.elevation_deg = 27.0;
        p.exposure_ev = -0.5;
        p.bloom_intensity = 0.6;
        p.tonemapping = "AgX".to_string();
        p.shadow_quality = "On".to_string();
        p.auto_exposure = false;
        p.auto_exposure_max_boost = 1.5;
        p.shadow_brightness = 0.35;
        p.soft_shadows = false;
        p.taa_enabled = false;
        p.smaa_enabled = true;
        p.vsync_enabled = false;
        p.render_resolution = "Custom…".to_string();
        p.theme_mode = "Dark".to_string();
        p.render_res_custom = [1600, 900];
        p.display_mode = "Light".to_string();
        p.render_mode = "Panorama".to_string();
        p.render_quality = "Ultra".to_string();
        p.view_preset = "Draft".to_string();
        p.low_vram = true;
        p.ground_brightness = 1.5;
        p.denoise = true;
        p.vignette_enabled = true;
        p.vignette_intensity = 0.7;
        p.vignette_radius = 0.9;
        p.ca_enabled = true;
        p.ca_intensity = 0.04;
        p.distortion_enabled = true;
        p.distortion_intensity = -0.4;
        p.dof_enabled = true;
        p.dof_focal_distance = 5.5;
        p.dof_aperture_f_stops = 1.8;
        p.dof_bokeh = true;
        p.ssao_enabled = true;
        p.ssao_radius = 1.1;
        p.ssao_quality = 3;
        p.grain_enabled = true;
        p.grain_amount = 0.08;
        p.sharpen_enabled = true;
        p.sharpen_amount = 0.6;
        p.grade_enabled = true;
        p.grade_saturation = 1.2;
        p.grade_contrast = 1.1;
        p.render_exr = true;
        p.motion_blur_enabled = true;
        p.motion_blur_shutter = 0.7;
        p.motion_blur_samples = 2;
        p.transparent_bg = true;
        p.watermark_enabled = true;
        p.watermark_text = "Studio K".to_string();
        p.watermark_opacity = 0.75;
        p.render_output_dir = Some("D:/Render".to_string());
        p.tour_waypoints = vec![TourWaypoint {
            name: "A".to_string(),
            target: [0.0, 0.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
        }];
        p.tour_leg_seconds = 5.0;
        p.sky_mode = "Custom".to_string();
        p.custom_sky_color = [0.1, 0.2, 0.3];
        p.hdri_path = Some("C:/hdri/sky.hdr".to_string());
        p.fog = true;
        p.fog_density = 0.02;
        p.caustics = true;
        p.object_moves.insert(
            "Sofa".to_string(),
            ObjectMove {
                translation: [1.0, 0.0, -0.5],
                rotation: [0.0, 0.7071, 0.0, 0.7071],
                scale: 1.5,
                mirror: [false; 3],
            },
        );
        p.groups.push(ObjectGroup {
            name: "Group 1".to_string(),
            members: vec!["Sofa".to_string(), "Meja".to_string()],
            transform: ObjectMove::default(),
        });
        p.locked_objects.push("Pintu".to_string());
        p.hidden_objects.push("Tirai".to_string());
        p.ground = "Gravel".to_string();
        p.hidden_layers = vec!["Vegetation".to_string()];
        p.materials = vec![MaterialOverride {
            name: "Bois222".to_string(),
            albedo: [0.5, 0.4, 0.3],
            roughness: 0.6,
            transmission: 0.7,
            subsurface: 0.4,
            ior: 1.33,
            normal_map: Some("C:/maps/wood_normal.png".to_string()),
            normal_auto: true,
            ..Default::default()
        }];
        p.custom_materials = vec![MaterialOverride {
            name: "Material 1".to_string(),
            albedo: [1.0, 1.0, 1.0],
            roughness: 0.9,
            ..Default::default()
        }];
        p.layer_materials
            .insert("Wall".to_string(), "Material 1".to_string());
        p.custom_scenes = vec![crate::arunika_ui::CustomScene {
            name: "Scene 1".to_string(),
            target: [1.0, 2.0, 3.0],
            yaw: 0.7,
            pitch: 0.3,
            distance: 15.0,
            fov_h_deg: 60.0,
            display_mode: "Perspective".to_string(),
            hidden_layers: vec!["Roof".to_string()],
            look: Some(crate::arunika_ui::SceneLook::new(45.0, 20.0, 5000.0, -1.0, 10.0, true, false, true, false, 0.25)),
        }];
        p.custom_layers = vec!["Layer 1".to_string()];
        p.object_layers
            .insert("Sofa".to_string(), "Layer 1".to_string());
        p.coord_system = "Local".to_string();
        p.camera = Some(CameraState {
            target: [1.0, 2.0, 3.0],
            yaw: 0.7,
            pitch: 0.3,
            distance: 15.0,
        });
        p.lights = vec![LightState {
            name: "Point Light 1".to_string(),
            kind: crate::lights::LightKind::Point,
            position: [1.0, 2.5, 3.0],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 0.95, 0.85],
            temperature_kelvin: 4000.0,
            intensity: 400.0,
            range: 10.0,
            size: 0.16,
            inner_angle_deg: 0.0,
            outer_angle_deg: 45.0,
            on: true,
            cast_shadow: true,
            fixture_visible: true,
            light_only: false,
            ..LightState::default()
        }];
        p
    }

    #[test]
    fn object_move_mirror_flips_scale_sign() {
        // Flip X: negative x scale, y/z unchanged — used for mirroring.
        let mv = ObjectMove {
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: 2.0,
            mirror: [true, false, false],
        };
        let (_, _, scale) = mv.apply_to([0.0; 3]);
        assert_eq!(scale, Vec3::new(-2.0, 2.0, 2.0));
        let plain = ObjectMove::default();
        let (_, _, scale) = plain.apply_to([1.0, 2.0, 3.0]);
        assert_eq!(scale, Vec3::ONE, "default is not mirrored");
    }

    #[test]
    fn json_round_trip() {
        let p = sample();
        let json = serde_json::to_string_pretty(&p).unwrap();
        let back: ProjectFile = serde_json::from_str(&json).unwrap();
        assert_eq!(back.version, PROJECT_VERSION);
        assert_eq!(back.model_path.as_deref(), Some("C:/model/SD-02.skp"));
        assert!((back.sun.azimuth_deg - 50.0).abs() < 1e-6);
        assert_eq!(back.tonemapping, "AgX");
        assert_eq!(back.shadow_quality, "On");
        assert!(!back.auto_exposure, "auto exposure is persisted");
        assert_eq!(back.render_resolution, "Custom…", "resolution preset is persisted");
        assert_eq!(back.theme_mode, "Dark", "theme is persisted");
        assert_eq!(back.render_res_custom, [1600, 900], "custom size is persisted");
        assert!((back.auto_exposure_max_boost - 1.5).abs() < 1e-6);
        assert!((back.shadow_brightness - 0.35).abs() < 1e-6, "shadow brightness is persisted");
        assert!(!back.soft_shadows, "soft shadow toggle is persisted");
        assert!(!back.taa_enabled, "TAA toggle is persisted");
        assert!(back.smaa_enabled, "SMAA toggle is persisted");
        assert!(!back.vsync_enabled, "VSync toggle is persisted");
        assert_eq!(back.display_mode, "Light", "display mode is persisted");
        assert_eq!(back.render_mode, "Panorama", "render mode is persisted");
        assert_eq!(back.render_quality, "Ultra", "render quality is persisted");
        assert_eq!(back.view_preset, "Draft", "viewport preset is persisted");
        assert!(back.low_vram, "low VRAM is persisted");
        assert!((back.ground_brightness - 1.5).abs() < 1e-6, "ground brightness is persisted");
        assert!(back.denoise, "denoise is persisted");
        assert!(back.vignette_enabled, "vignette is persisted");
        assert!((back.vignette_intensity - 0.7).abs() < 1e-6, "vignette intensity is persisted");
        assert!((back.vignette_radius - 0.9).abs() < 1e-6, "vignette radius is persisted");
        assert!(back.ca_enabled, "CA is persisted");
        assert!((back.ca_intensity - 0.04).abs() < 1e-6, "CA intensity is persisted");
        assert!(back.distortion_enabled, "distortion is persisted");
        assert!((back.distortion_intensity - -0.4).abs() < 1e-6, "distortion is persisted");
        assert!(back.dof_enabled, "DOF is persisted");
        assert!((back.dof_focal_distance - 5.5).abs() < 1e-6, "DOF focal is persisted");
        assert!((back.dof_aperture_f_stops - 1.8).abs() < 1e-6, "DOF aperture is persisted");
        assert!(back.dof_bokeh, "DOF bokeh is persisted");
        assert!(back.ssao_enabled, "SSAO is persisted");
        assert!((back.ssao_radius - 1.1).abs() < 1e-6, "SSAO radius is persisted");
        assert_eq!(back.ssao_quality, 3, "SSAO quality is persisted");
        assert!(back.grain_enabled, "grain is persisted");
        assert!((back.grain_amount - 0.08).abs() < 1e-6, "grain amount is persisted");
        assert!(back.sharpen_enabled, "sharpen is persisted");
        assert!((back.sharpen_amount - 0.6).abs() < 1e-6, "sharpen amount is persisted");
        assert!(back.grade_enabled, "grade is persisted");
        assert!((back.grade_saturation - 1.2).abs() < 1e-6, "grade saturation is persisted");
        assert!((back.grade_contrast - 1.1).abs() < 1e-6, "grade contrast is persisted");
        assert!(back.render_exr, "EXR is persisted");
        assert!(back.motion_blur_enabled, "motion blur is persisted");
        assert!((back.motion_blur_shutter - 0.7).abs() < 1e-6, "MB shutter is persisted");
        assert_eq!(back.motion_blur_samples, 2, "MB samples is persisted");
        assert!(back.transparent_bg, "transparent bg is persisted");
        assert!(back.watermark_enabled, "watermark is persisted");
        assert_eq!(back.watermark_text, "Studio K", "watermark text is persisted");
        assert!((back.watermark_opacity - 0.75).abs() < 1e-6, "watermark opacity is persisted");
        assert_eq!(back.render_output_dir.as_deref(), Some("D:/Render"), "output folder is persisted");
        assert_eq!(back.tour_waypoints.len(), 1, "tour waypoint is persisted");
        assert_eq!(back.tour_waypoints[0].name, "A");
        assert!((back.tour_leg_seconds - 5.0).abs() < 1e-6, "tour leg duration is persisted");
        assert_eq!(back.object_moves.len(), 1, "object moves are persisted");
        assert_eq!(back.groups.len(), 1, "group is persisted");
        assert_eq!(back.groups[0].members, vec!["Sofa", "Meja"]);
        assert_eq!(back.sky_mode, "Custom");
        assert_eq!(back.custom_sky_color, [0.1, 0.2, 0.3]);
        assert_eq!(back.hdri_path.as_deref(), Some("C:/hdri/sky.hdr"));
        assert!(back.fog);
        assert!((back.fog_density - 0.02).abs() < 1e-6);
        assert!(back.caustics);
        assert_eq!(back.locked_objects, vec!["Pintu"]);
        assert_eq!(back.hidden_objects, vec!["Tirai"]);
        let mv = &back.object_moves["Sofa"];
        assert!((mv.translation[0] - 1.0).abs() < 1e-6);
        assert!((mv.scale - 1.5).abs() < 1e-6);
        assert_eq!(back.ground, "Gravel", "ground type is persisted");
        assert!((back.bloom_intensity - 0.6).abs() < 1e-6);
        assert_eq!(back.hidden_layers, vec!["Vegetation".to_string()]);
        assert_eq!(back.materials.len(), 1);
        assert_eq!(back.materials[0].name, "Bois222");
        assert!((back.materials[0].roughness - 0.6).abs() < 1e-6);
        assert!((back.materials[0].transmission - 0.7).abs() < 1e-6);
        assert!((back.materials[0].subsurface - 0.4).abs() < 1e-6);
        assert!((back.materials[0].ior - 1.33).abs() < 1e-6);
        // Maps + custom materials + layer assignments survive the round-trip.
        assert_eq!(
            back.materials[0].normal_map.as_deref(),
            Some("C:/maps/wood_normal.png")
        );
        assert!(back.materials[0].normal_auto, "auto map flag is persisted");
        // Per-slot strengths + toggles survive the round-trip (default 1.0 / on).
        assert!((back.materials[0].rough_strength - 1.0).abs() < 1e-6);
        assert!((back.materials[0].metal_strength - 1.0).abs() < 1e-6);
        assert!(back.materials[0].normal_on, "slot toggle is persisted");
        assert!(back.materials[0].rough_on);
        assert!(back.materials[0].metal_on);
        assert!(back.materials[0].ao_on);
        assert!(back.materials[0].depth_on);
        assert!((back.materials[0].specular - 0.5).abs() < 1e-6);
        assert_eq!(back.custom_materials.len(), 1);
        assert_eq!(back.custom_materials[0].name, "Material 1");
        assert_eq!(
            back.layer_materials.get("Wall").map(|s| s.as_str()),
            Some("Material 1")
        );
        assert_eq!(back.lights.len(), 1);
        assert_eq!(back.lights[0].name, "Point Light 1");
        assert_eq!(
            back.lights[0].kind,
            crate::lights::LightKind::Point
        );
        assert!((back.lights[0].intensity - 400.0).abs() < 1e-6);
        assert_eq!(back.camera.as_ref().unwrap().distance, 15.0);
        // Custom scenes + custom layers + coordinate system survive the round-trip.
        assert_eq!(back.custom_scenes.len(), 1, "custom scene is persisted");
        assert_eq!(back.custom_scenes[0].name, "Scene 1");
        assert!((back.custom_scenes[0].yaw - 0.7).abs() < 1e-6);
        assert_eq!(
            back.custom_scenes[0].hidden_layers,
            vec!["Roof".to_string()]
        );
        // Scene look (update 15 round 2) survives the round-trip.
        let look = back.custom_scenes[0].look.as_ref().expect("scene look is persisted");
        assert!((look.sun_azimuth_deg - 45.0).abs() < 1e-6);
        assert!((look.sun_elevation_deg - 20.0).abs() < 1e-6);
        assert!((look.sun_intensity - 5000.0).abs() < 1e-3);
        assert!((look.exposure_ev - -1.0).abs() < 1e-6);
        assert_eq!(back.custom_layers, vec!["Layer 1".to_string()]);
        assert_eq!(
            back.object_layers.get("Sofa").map(|s| s.as_str()),
            Some("Layer 1")
        );
        assert_eq!(back.coord_system, "Local", "coordinate system is persisted");
    }

    #[test]
    fn old_or_partial_file_loads_with_defaults() {
        // File from an old version: only version + model_path.
        let json = r#"{"version": 1, "model_path": "x.skp", "future_field": true}"#;
        let p: ProjectFile = serde_json::from_str(json).unwrap();
        assert_eq!(p.model_path.as_deref(), Some("x.skp"));
        assert!((p.sun.azimuth_deg - 318.0).abs() < 1e-6);
        assert_eq!(p.tonemapping, "AgX");
        assert!(p.materials.is_empty());
        assert!(p.lights.is_empty());
        assert!(p.camera.is_none());
    }

    #[test]
    fn tonemapping_names_round_trip() {
        for tm in [
            Tonemapping::None,
            Tonemapping::Reinhard,
            Tonemapping::AcesFitted,
            Tonemapping::AgX,
        ] {
            assert_eq!(tonemapping_from_name(tonemapping_name(tm)), tm);
        }
        assert_eq!(tonemapping_from_name("unknown"), Tonemapping::AgX);
    }

    fn temp_project_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("arunika-proj-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn versions_keep_newest_ten() {
        let dir = temp_project_dir("versions");
        let proj_path = dir.join("cabin.anka");
        std::fs::write(&proj_path, "{}").unwrap();
        // 12 saves, each 1 second newer (file names contain
        // a timestamp, so their order is chronological).
        for i in 0..12 {
            backup_versions(&proj_path).unwrap();
            // Make sure the file names differ: move the file clock back by
            // rewriting it after changing the contents (names use the running
            // seconds — pause 1.1 seconds so the timestamp shifts).
            std::thread::sleep(std::time::Duration::from_millis(1100));
            std::fs::write(&proj_path, format!("{{\"v\": {i}}}")).unwrap();
        }
        let versions = list_versions(&proj_path);
        assert_eq!(versions.len(), MAX_VERSIONS);
        // Newest first: file names decrease lexically.
        for w in versions.windows(2) {
            assert!(w[0].file_name() > w[1].file_name());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_and_load_file() {
        let dir = temp_project_dir("save-load");
        let path = dir.join("test.anka");
        save_to(&path, &sample()).unwrap();
        let back = load_from(&path).unwrap();
        assert_eq!(back.model_path, sample().model_path);
        assert_eq!(back.materials[0].name, "Bois222");
        // (update 34, item 4a): SSR survives the round-trip (default true);
        // an old file without this field still loads with SSR on.
        assert!(back.ssr_enabled, "SSR defaults to on");
        let mut p = sample();
        p.ssr_enabled = false;
        save_to(&path, &p).unwrap();
        assert!(
            !load_from(&path).unwrap().ssr_enabled,
            "SSR off must be persisted"
        );
        let text = std::fs::read_to_string(&path).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        v.as_object_mut().unwrap().remove("ssr_enabled");
        std::fs::write(&path, serde_json::to_string(&v).unwrap()).unwrap();
        assert!(
            load_from(&path).unwrap().ssr_enabled,
            "old file without ssr_enabled: defaults to on"
        );
        assert!(load_from(&dir.join("no-such.anka")).is_err());
        assert!(load_from(&dir.join("test.anka")).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recent_list_dedupes_and_caps() {
        let mut recent = Vec::new();
        for i in 0..10 {
            push_recent(&mut recent, &PathBuf::from(format!("p{i}.anka")));
        }
        assert_eq!(recent.len(), 8);
        assert_eq!(recent[0], PathBuf::from("p9.anka"));
        push_recent(&mut recent, &PathBuf::from("p5.anka"));
        assert_eq!(recent.len(), 8);
        assert_eq!(recent[0], PathBuf::from("p5.anka"));
    }

    #[test]
    fn phase4_round_trip_and_legacy_compat() {
        let mut ui = UiState::default();
        ui.cloud_on = true;
        ui.cumulus_kind = "Cirrus".to_string();
        ui.cloud_amount = 0.72;
        ui.mid_clouds = 0.25;
        ui.cirrus = 0.65;
        ui.random_seed = 99;
        ui.aspect = crate::arunika_ui::AspectRatio::Ratio169;
        ui.export_mat_id = true;
        ui.export_depth = true;
        ui.clips.push(TourWaypoint {
            name: "Slide 1".to_string(),
            target: [1.0, 2.0, 3.0],
            yaw: 0.5,
            pitch: 0.1,
            distance: 12.0,
            fov_h_deg: 50.0,
        });
        ui.fly_mode = true;
        ui.movement_speed = 9.5;
        ui.vertical_shift = 0.22;
        ui.tour_loop = true;
        ui.video_fps = 30;
        ui.video_res_idx = 1;
        ui.video_orbit_seconds = 12.0;
        ui.video_output = "demo.mp4".to_string();
        ui.pano_resolution = crate::arunika_ui::PanoResolution::R8K;
        ui.comp_grid = crate::arunika_ui::CompositionGrid::GoldenRatio;

        let sun = SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 42.0,
            intensity: 40_000.0,
            temperature_kelvin: 5600.0,
        };
        let orbit = OrbitState {
            target: Vec3::ZERO,
            yaw: 0.4,
            pitch: 0.2,
            distance: 10.0,
            home: (Vec3::ZERO, 0.4, 0.2, 10.0),
            drag_started_in_viewport: false,
        };
        let mut std_mats = Assets::<StandardMaterial>::default();
        let mut meshes = Assets::<Mesh>::default();
        let mut mat = crate::arunika_ui::MatEntry {
            name: "Oak".to_string(),
            is_custom: false,
            albedo: [0.5, 0.35, 0.2],
            roughness: 0.45,
            opacity: 1.0,
            metallic: 0.1,
            transmission: 0.0,
            subsurface: 0.0,
            alpha_mask: 0.0,
            clearcoat: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0; 3],
            attenuation_distance: 1.0,
            anisotropy_strength: 0.0,
            anisotropy_rotation_deg: 0.0,
            specular_tint: [1.0; 3],
            double_sided: false,
            unlit: false,
            parallax_scale: 0.01,
            normal: 0.4,
            specular: 0.5,
            ao: 0.8,
            rough_strength: 0.65,
            metal_strength: 0.35,
            normal_on: false,
            normal_flip_y: false,
            rough_on: false,
            metal_on: false,
            ao_on: false,
            depth_on: true,
            depth_invert: true,
            base_tex: None,
            base_has_alpha: false,
            normal_tex: None,
            metal_rough_tex: None,
            normal_src_tex: None,
            occlusion_src_tex: None,
            rough_src_tex: None,
            metal_src_tex: None,
            occlusion_tex: None,
            depth_tex: None,
            depth_src_tex: None,
            depth_invert_applied: false,
            normal_applied: 0.4,
            ao_applied: 0.8,
            metal_rough_dirty: false,
            roughness_invert: false,
            maps_pending: false,
            base_map_path: Some("C:/tex/base.png".to_string()),
            normal_map_path: None,
            rough_map_path: Some("C:/tex/rough.png".to_string()),
            metal_map_path: None,
            ao_map_path: None,
            depth_map_path: None,
            normal_auto: false,
            rough_auto: false,
            ao_auto: true,
            depth_auto: false,
            handle: std_mats.add(StandardMaterial::default()),
            parts: Vec::new(),
            cull: arunika_core::CullMode::Back,
            emissive: false,
            emissive_intensity: 0.0,
            emissive_range: 10.0,
            emissive_light_only: false,
            emissive_fixture_visible: true,
            emissive_cast_shadow: false,
            emissive_color: [1.0; 3],
            cast_shadow: true,
            uv_stretch: [1.5, 2.0],
            uv_offset: [0.1, -0.2],
            uv_rotate_deg: 45.0,
            tex_scale: 2.0,
            tex_rot_deg: 0.0,
            uv_flip_h: true,
            uv_flip_v: false,
            triplanar_uv: true,
            edge_bevel_mm: 6.5,
            template: "Custom".to_string(),
            arch_preset: Some("Arch:BrushedSteel".to_string()),
            user_edited: false,
        };
        ui.section_cut_enabled = true;
        ui.section_axis = 2;
        ui.section_offset = 0.42;
        ui.section_flip = true;
        ui.section_show_plane = false;
        ui.bounce_gi = 1.45;
        let proj = collect(Path::new("model.skp"), &sun, &ui, &orbit, &[mat.clone()]);
        let json = serde_json::to_string(&proj).expect("serialize");
        let parsed: ProjectFile = serde_json::from_str(&json).expect("deserialize");

        let mut ui2 = UiState::default();
        let mut sun2 = SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 42.0,
            intensity: 40_000.0,
            temperature_kelvin: 5600.0,
        };
        let mut orbit2 = OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 5.0,
            home: (Vec3::ZERO, 0.0, 0.0, 5.0),
            drag_started_in_viewport: false,
        };
        mat.rough_strength = 1.0;
        mat.rough_on = true;
        mat.metal_on = true;
        let mut mats2 = vec![mat];
        let mut app = App::new();
        let mut cmds = app.world_mut().commands();
        apply(&parsed, &mut sun2, &mut ui2, &mut orbit2, &mut mats2, &mut std_mats, &mut meshes, &mut cmds);

        assert!(ui2.cloud_on);
        assert_eq!(ui2.cumulus_kind, "Cirrus");
        assert!((ui2.cloud_amount - 0.72).abs() < 1e-5);
        assert!((ui2.mid_clouds - 0.25).abs() < 1e-5);
        assert!((ui2.cirrus - 0.65).abs() < 1e-5);
        assert_eq!(ui2.random_seed, 99);
        assert_eq!(ui2.aspect, crate::arunika_ui::AspectRatio::Ratio169);
        assert!(ui2.export_mat_id && ui2.export_depth);
        assert!(mats2[0].ao_auto);
        assert_eq!(mats2[0].arch_preset.as_deref(), Some("Arch:BrushedSteel"));
        assert_eq!(ui2.clips.len(), 1);
        assert!(ui2.fly_mode && (ui2.movement_speed - 9.5).abs() < 1e-5);
        assert!((ui2.vertical_shift - 0.22).abs() < 1e-5);
        assert!(ui2.tour_loop);
        assert_eq!(ui2.video_fps, 30);
        assert_eq!(ui2.video_res_idx, 1);
        assert_eq!(ui2.video_output, "demo.mp4");
        assert_eq!(ui2.pano_resolution, crate::arunika_ui::PanoResolution::R8K);
        assert_eq!(ui2.comp_grid, crate::arunika_ui::CompositionGrid::GoldenRatio);
        // Check all 7 restored MaterialOverride fields + rough_map + UV transforms!
        assert!((mats2[0].rough_strength - 0.65).abs() < 1e-5);
        assert!((mats2[0].metal_strength - 0.35).abs() < 1e-5);
        assert!(!mats2[0].normal_on && !mats2[0].rough_on && !mats2[0].metal_on && !mats2[0].ao_on);
        assert!(mats2[0].depth_on && mats2[0].metal_rough_dirty);
        assert_eq!(mats2[0].rough_map_path.as_deref(), Some("C:/tex/rough.png"));
        assert_eq!(mats2[0].uv_stretch, [1.5, 2.0]);

        // Legacy minimal JSON and removed-entourage JSON both deserialize cleanly with defaults.
        let legacy: ProjectFile = serde_json::from_str(
            r#"{"version": 1, "terrain_amplitude": 2.0, "wind_sway": 0.5, "placed_props": [{"kind": "Tree"}]}"#,
        )
        .expect("legacy load");
        assert!((legacy.auto_exposure_max_boost - 2.5).abs() < 1e-5);
        assert!((legacy.distortion_intensity - 0.05).abs() < 1e-5);
        assert_eq!(legacy.pano_resolution, crate::arunika_ui::PanoResolution::R4K);
        assert_eq!(legacy.aspect, "Original");
        assert!(!legacy.section_cut_enabled);
        assert_eq!(legacy.section_axis, 1);
        assert!((legacy.bounce_gi - 1.0).abs() < 1e-5);

        assert!(ui2.section_cut_enabled && ui2.section_axis == 2 && ui2.section_flip && !ui2.section_show_plane);
        assert!((ui2.section_offset - 0.42).abs() < 1e-5);
        assert!((ui2.bounce_gi - 1.45).abs() < 1e-5);
        assert!(mats2[0].triplanar_uv);
        assert!((mats2[0].edge_bevel_mm - 6.5).abs() < 1e-5);
    }

    #[test]
    fn portable_project_bundles_assets_and_resolves_relative_paths() {
        let root = std::env::temp_dir().join(format!("arunika-portable-test-{}", std::process::id()));
        let src_dir = root.join("src_assets");
        let dst_dir = root.join("packaged");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&src_dir).expect("mkdir src");
        std::fs::create_dir_all(&dst_dir).expect("mkdir dst");

        let model_f = src_dir.join("house.skp");
        let tex_f = src_dir.join("brick.png");
        let ies_f = src_dir.join("spot.ies");
        std::fs::write(&model_f, b"skp-data").expect("write model");
        std::fs::write(&tex_f, b"png-data").expect("write tex");
        std::fs::write(&ies_f, b"IESNA:LM-63").expect("write ies");

        let mut proj = ProjectFile::default();
        proj.model_path = Some(model_f.to_string_lossy().to_string());
        let mut mat = MaterialOverride::default();
        mat.name = "Brick".to_string();
        mat.base_map = Some(tex_f.to_string_lossy().to_string());
        proj.materials.push(mat);
        let mut light = LightState::default();
        light.ies_profile = Some(ies_f.to_string_lossy().to_string());
        proj.lights.push(light);

        let proj_path = dst_dir.join("demo.anka");
        let bundled = bundle_portable_project(&proj_path, &mut proj).expect("bundle succeeds");
        assert_eq!(bundled, 3);
        assert_eq!(proj.model_path.as_deref(), Some("demo_assets/house.skp"));
        assert_eq!(proj.materials[0].base_map.as_deref(), Some("demo_assets/brick.png"));
        assert_eq!(proj.lights[0].ies_profile.as_deref(), Some("demo_assets/spot.ies"));
        save_to(&proj_path, &proj).expect("save portable .anka");

        // Remove original folder to verify loaded project reads strictly from demo_assets/
        std::fs::remove_dir_all(&src_dir).expect("remove src");
        let loaded = load_from(&proj_path).expect("load portable .anka");
        let resolved_model = PathBuf::from(loaded.model_path.expect("model resolved"));
        let resolved_tex = PathBuf::from(loaded.materials[0].base_map.clone().expect("tex resolved"));
        let resolved_ies = PathBuf::from(loaded.lights[0].ies_profile.clone().expect("ies resolved"));
        assert!(resolved_model.exists());
        assert!(resolved_tex.exists());
        assert!(resolved_ies.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn find_saved_config_for_model_prefers_sidecar_then_autosave_then_recent() {
        let root = std::env::temp_dir().join(format!("arunika-autoconfig-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("mkdir");

        let model_f = root.join("Kitchen.skp");
        std::fs::write(&model_f, b"skp").expect("write model");

        let sidecar = sidecar_project_path(&model_f).expect("sidecar");
        assert_eq!(sidecar.file_name().unwrap().to_str().unwrap(), "Kitchen.anka");

        let auto = crate::autosave::autosave_target_path(&model_f);
        let custom_recent = root.join("custom_saved.anka");

        let mut proj = ProjectFile::default();
        proj.model_path = Some(model_f.to_string_lossy().to_string());
        save_to(&custom_recent, &proj).expect("save recent");

        // 1. Only recent exists -> picks recent
        let picked = find_saved_config_for_model(&model_f, &[custom_recent.clone()]);
        assert_eq!(picked.as_deref(), Some(custom_recent.as_path()));

        // 2. Autosave exists -> beats recent
        save_to(&auto, &proj).expect("save autosave");
        let picked = find_saved_config_for_model(&model_f, &[custom_recent.clone()]);
        assert_eq!(picked.as_deref(), Some(auto.as_path()));

        // 3. Explicit sidecar exists -> beats autosave and recent when saved in the same moment
        save_to(&sidecar, &proj).expect("save sidecar");
        let picked = find_saved_config_for_model(&model_f, &[custom_recent.clone()]);
        assert_eq!(picked.as_deref(), Some(sidecar.as_path()));

        // 4. If a recent project .anka was saved noticeably later than sidecar, newest wins
        let future = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&custom_recent)
            .expect("open recent")
            .set_modified(future)
            .expect("set_modified");
        let picked_newest = find_saved_config_for_model(&model_f, &[custom_recent.clone()]);
        assert_eq!(picked_newest.as_deref(), Some(custom_recent.as_path()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn viewer_preferences_default_and_round_trip() {
        let def: ViewerPreferences = serde_json::from_str("{}").unwrap();
        assert!(def.show_control_guide_on_launch);

        let root = std::env::temp_dir().join(format!("arunika_prefs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let file = root.join("nested").join("preferences.json");
        let saved = ViewerPreferences {
            show_control_guide_on_launch: false,
        };
        save_viewer_preferences_to(&file, &saved);
        let loaded = load_viewer_preferences_from(&file);
        assert_eq!(loaded, saved);
        let _ = std::fs::remove_dir_all(&root);
    }
}
