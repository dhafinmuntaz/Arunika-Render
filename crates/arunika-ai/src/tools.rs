//! Typed JSON tool declarations and parsers for Arunika AI Render Director (12 full-control tools).

use serde::{Deserialize, Serialize};
use serde_json::json;

/// JSON Schema description exported to Gemini / Claude / OpenAI-compatible tool-calling APIs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: serde_json::Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialPatch {
    pub material_name: String,
    pub albedo: Option<[f32; 3]>,
    pub roughness: Option<f32>,
    pub metallic: Option<f32>,
    pub ior: Option<f32>,
    pub transmission: Option<f32>,
    pub subsurface: Option<f32>,
    pub clearcoat: Option<f32>,
    pub opacity: Option<f32>,
    pub alpha_mask: Option<f32>,
    pub specular: Option<f32>,
    pub normal_strength: Option<f32>,
    pub ao_strength: Option<f32>,
    pub auto_maps: Option<bool>,
    pub emissive: Option<bool>,
    pub emissive_intensity: Option<f32>,
    pub emissive_color: Option<[f32; 3]>,
    pub uv_scale: Option<f32>,
    pub uv_rotate_deg: Option<f32>,
    pub template_preset: Option<String>,
    pub library_material: Option<String>,
    pub emissive_light_only: Option<bool>,
    pub emissive_cast_shadow: Option<bool>,
    pub cast_shadow: Option<bool>,
    pub triplanar_uv: Option<bool>,
    pub edge_bevel_mm: Option<f32>,
    pub double_sided: Option<bool>,
    pub thickness: Option<f32>,
    pub attenuation_color: Option<[f32; 3]>,
    pub attenuation_distance: Option<f32>,
    pub anisotropy_strength: Option<f32>,
    pub anisotropy_rotation_deg: Option<f32>,
    pub specular_tint: Option<[f32; 3]>,
    pub unlit: Option<bool>,
    pub parallax_scale: Option<f32>,
    pub emissive_range: Option<f32>,
    pub emissive_fixture_visible: Option<bool>,
    pub uv_stretch: Option<[f32; 2]>,
    pub uv_offset: Option<[f32; 2]>,
    pub uv_flip_h: Option<bool>,
    pub uv_flip_v: Option<bool>,
    pub reset_uv: Option<bool>,
    pub normal_on: Option<bool>,
    pub rough_on: Option<bool>,
    pub metal_on: Option<bool>,
    pub ao_on: Option<bool>,
    pub depth_on: Option<bool>,
    pub metal_strength: Option<f32>,
    pub rough_strength: Option<f32>,
    pub clear_maps: Option<bool>,
    pub template_flow_speed: Option<f32>,
    pub assign_to_layer: Option<String>,
    pub detach_from_layer: Option<String>,
}

impl Default for MaterialPatch {
    fn default() -> Self {
        Self {
            material_name: String::new(),
            albedo: None,
            roughness: None,
            metallic: None,
            ior: None,
            transmission: None,
            subsurface: None,
            clearcoat: None,
            opacity: None,
            alpha_mask: None,
            specular: None,
            normal_strength: None,
            ao_strength: None,
            auto_maps: None,
            emissive: None,
            emissive_intensity: None,
            emissive_color: None,
            uv_scale: None,
            uv_rotate_deg: None,
            template_preset: None,
            library_material: None,
            emissive_light_only: None,
            emissive_cast_shadow: None,
            cast_shadow: None,
            triplanar_uv: None,
            edge_bevel_mm: None,
            double_sided: None,
            thickness: None,
            attenuation_color: None,
            attenuation_distance: None,
            anisotropy_strength: None,
            anisotropy_rotation_deg: None,
            specular_tint: None,
            unlit: None,
            parallax_scale: None,
            emissive_range: None,
            emissive_fixture_visible: None,
            uv_stretch: None,
            uv_offset: None,
            uv_flip_h: None,
            uv_flip_v: None,
            reset_uv: None,
            normal_on: None,
            rough_on: None,
            metal_on: None,
            ao_on: None,
            depth_on: None,
            metal_strength: None,
            rough_strength: None,
            clear_maps: None,
            template_flow_speed: None,
            assign_to_layer: None,
            detach_from_layer: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LightOp {
    /// `"add"`, `"update"`, `"delete"`, `"clear_non_synced"`.
    pub action: String,
    pub name: String,
    /// `"Point"`, `"Spot"`, `"Rect"`, `"Strip"`, `"Disc"`.
    pub kind: Option<String>,
    pub position: Option<[f32; 3]>,
    pub screen_uv: Option<[f32; 2]>,
    pub surface_offset_m: Option<f32>,
    pub aim_at: Option<[f32; 3]>,
    pub direction: Option<[f32; 3]>,
    pub right_axis: Option<[f32; 3]>,
    pub group: Option<String>,
    pub target_group: Option<String>,
    pub link_shared_defs: Option<bool>,
    pub show_light_source: Option<bool>,
    pub temperature_kelvin: Option<f32>,
    pub color: Option<[f32; 3]>,
    pub intensity_lumens: Option<f32>,
    pub range: Option<f32>,
    pub size: Option<f32>,
    pub inner_angle_deg: Option<f32>,
    pub outer_angle_deg: Option<f32>,
    pub cast_shadow: Option<bool>,
    pub fixture_visible: Option<bool>,
    pub light_only: Option<bool>,
    pub on: Option<bool>,
    pub ies_profile: Option<String>,
}

impl Default for LightOp {
    fn default() -> Self {
        Self {
            action: "add".to_string(),
            name: String::new(),
            kind: None,
            position: None,
            screen_uv: None,
            surface_offset_m: None,
            aim_at: None,
            direction: None,
            right_axis: None,
            group: None,
            target_group: None,
            link_shared_defs: None,
            show_light_source: None,
            temperature_kelvin: None,
            color: None,
            intensity_lumens: None,
            range: None,
            size: None,
            inner_angle_deg: None,
            outer_angle_deg: None,
            cast_shadow: None,
            fixture_visible: None,
            light_only: None,
            on: None,
            ies_profile: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvironmentPatch {
    pub sun_azimuth_deg: Option<f32>,
    pub sun_elevation_deg: Option<f32>,
    pub sun_intensity: Option<f32>,
    pub sun_kelvin: Option<f32>,
    pub north_offset_deg: Option<f32>,
    /// `"Noon"`, `"Blazing"`, `"Overcast"`, `"Dusk"`, `"Night"`.
    pub time_of_day_preset: Option<String>,
    /// `"GeoSky"`, `"Custom"`, `"Hdri"`.
    pub sky_mode: Option<String>,
    pub custom_sky_color: Option<[f32; 3]>,
    pub hdri_path: Option<String>,
    pub clear_hdri: Option<bool>,
    pub env_intensity: Option<f32>,
    pub cloud_on: Option<bool>,
    pub cloud_kind: Option<String>,
    pub cloud_amount: Option<f32>,
    pub mid_clouds: Option<f32>,
    pub cirrus: Option<f32>,
    pub random_seed: Option<u32>,
    pub fog_on: Option<bool>,
    pub fog_density: Option<f32>,
    /// `"Grass"`, `"PlainWhite"`, `"Gravel"`, `"Grey"`, `"Water"`.
    pub ground_kind: Option<String>,
    pub ground_brightness: Option<f32>,
    pub exposure_ev: Option<f32>,
    pub auto_exposure: Option<bool>,
    pub auto_exposure_max_boost: Option<f32>,
    pub shadow_brightness: Option<f32>,
    pub shadow_quality: Option<String>,
    pub soft_shadows: Option<bool>,
    pub view_preset: Option<String>,
    pub caustics: Option<bool>,
    pub bounce_gi: Option<f32>,
    pub section_cut_enabled: Option<bool>,
    /// `"X"`, `"Y"`, or `"Z"`.
    pub section_axis: Option<String>,
    pub section_offset: Option<f32>,
    pub section_flip: Option<bool>,
    pub section_show_plane: Option<bool>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraPatch {
    pub eye: Option<[f32; 3]>,
    pub target: Option<[f32; 3]>,
    /// `"Front"`, `"Back"`, `"Left"`, `"Right"`, `"ThreeQuarterLeft"`, `"ThreeQuarterRight"`, `"Hero"`.
    pub frame_facade: Option<String>,
    pub eye_height_m: Option<f32>,
    pub fov_h_deg: Option<f32>,
    pub focal_mm: Option<f32>,
    /// `"Perspective"`, `"TwoPoint"`, `"Parallel"`.
    pub display_mode: Option<String>,
    pub vertical_shift: Option<f32>,
    pub dof_enabled: Option<bool>,
    pub dof_bokeh: Option<bool>,
    pub dof_focal_distance: Option<f32>,
    pub dof_aperture_f_stops: Option<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewOp {
    /// `"save_view"`, `"select_view"`, `"add_to_queue"`, `"update_view"`, `"delete_view"`.
    pub action: String,
    pub name: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PostFxPatch {
    /// `"AgX"`, `"ACES Fitted"`, `"Reinhard"`, `"None"`.
    pub tonemapping: Option<String>,
    pub bloom_intensity: Option<f32>,
    pub grade_enabled: Option<bool>,
    pub grade_saturation: Option<f32>,
    pub grade_contrast: Option<f32>,
    pub sharpen_enabled: Option<bool>,
    pub sharpen_amount: Option<f32>,
    pub vignette_enabled: Option<bool>,
    pub vignette_intensity: Option<f32>,
    pub vignette_radius: Option<f32>,
    pub grain_enabled: Option<bool>,
    pub grain_amount: Option<f32>,
    pub ca_enabled: Option<bool>,
    pub ca_intensity: Option<f32>,
    pub distortion_enabled: Option<bool>,
    pub distortion_intensity: Option<f32>,
    pub ssao_enabled: Option<bool>,
    pub ssao_radius: Option<f32>,
    pub ssao_quality: Option<u8>,
    pub dof_enabled: Option<bool>,
    pub dof_bokeh: Option<bool>,
    pub dof_focal_distance: Option<f32>,
    pub dof_aperture_f_stops: Option<f32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderPatch {
    /// `"RealtimeTiled"` or `"StudioPathTrace"`.
    pub engine: Option<String>,
    /// `"FollowWindow"`, `"720p"`, `"1080p"`, `"2K"`, `"4K"`.
    pub resolution: Option<String>,
    /// `"Medium"`, `"High"`, `"Ultra"`.
    pub quality: Option<String>,
    pub studio_spp: Option<u32>,
    pub max_bounces: Option<u32>,
    pub live_pt_enabled: Option<bool>,
    /// `"Image"`, `"Panorama"`, `"Video"`.
    pub render_mode: Option<String>,
    /// `"Original"`, `"16:9"`, `"4:3"`, `"3:2"`, `"1:1"`, `"9:16"`.
    pub aspect_ratio: Option<String>,
    pub denoise: Option<bool>,
    pub export_exr: Option<bool>,
    pub export_mat_id: Option<bool>,
    pub export_depth: Option<bool>,
    pub transparent_bg: Option<bool>,
    pub watermark_enabled: Option<bool>,
    pub watermark_text: Option<String>,
    pub watermark_opacity: Option<f32>,
    /// `"configure_only"`, `"render_now"`, `"queue_current_view"`, `"start_queue"`.
    pub action: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneOp {
    pub hide_layers: Option<Vec<String>>,
    pub show_layers: Option<Vec<String>>,
    pub hide_objects: Option<Vec<String>>,
    pub show_objects: Option<Vec<String>>,
    pub lock_objects: Option<Vec<String>>,
    pub unlock_objects: Option<Vec<String>>,
    /// `"Perspective"`, `"TwoPoint"`, `"Parallel"`, `"Light"`, `"Grid"`.
    pub display_mode: Option<String>,
    /// `"Off"`, `"RuleOfThirds"`, `"GoldenRatio"`, `"Diagonal"`, `"Crosshair"`.
    pub composition_grid: Option<String>,
    pub show_light_source: Option<bool>,
    pub render_frame_visible: Option<bool>,
    pub add_tour_waypoint: Option<String>,
    pub clear_tour: Option<bool>,
    pub camera_move_template: Option<String>,
}

/// Typed tool invocation emitted by any external vision/chat provider and executed natively in Arunika.
#[derive(Clone, Debug)]
pub enum AiToolCall {
    GetSceneSummary,
    CapturePreview { include_swatch_hint: bool },
    CaptureMaterialSwatches { max_materials: Option<usize> },
    BatchUpdateMaterials { updates: Vec<MaterialPatch> },
    ManageLights { ops: Vec<LightOp> },
    SetEnvironment(EnvironmentPatch),
    SetCamera(CameraPatch),
    ManageViews(ViewOp),
    SetPostFx(PostFxPatch),
    ConfigureAndRender(RenderPatch),
    ManageScene(SceneOp),
}

impl AiToolCall {
    pub fn name(&self) -> &'static str {
        match self {
            Self::GetSceneSummary => "get_scene_summary",
            Self::CapturePreview { .. } => "capture_preview",
            Self::CaptureMaterialSwatches { .. } => "capture_material_swatches",
            Self::BatchUpdateMaterials { .. } => "batch_update_materials",
            Self::ManageLights { .. } => "manage_lights",
            Self::SetEnvironment(_) => "set_environment",
            Self::SetCamera(_) => "set_camera",
            Self::ManageViews(_) => "manage_views",
            Self::SetPostFx(_) => "set_post_fx",
            Self::ConfigureAndRender(_) => "configure_and_render",
            Self::ManageScene(_) => "manage_scene",
        }
    }
}

/// Maps common model-invented tool aliases to Arunika's 11 canonical tool names.
pub fn canonical_tool_name(name: &str) -> Option<&'static str> {
    let normalized = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match normalized.as_str() {
        "get_scene_summary" | "scene_summary" | "inspect_scene" | "get_scene" => {
            Some("get_scene_summary")
        }
        "capture_preview" | "preview" | "screenshot" | "take_screenshot" => Some("capture_preview"),
        "capture_material_swatches"
        | "material_swatches"
        | "get_material_swatches"
        | "swatches" => Some("capture_material_swatches"),
        "batch_update_materials"
        | "update_materials"
        | "update_material"
        | "set_materials"
        | "set_material"
        | "edit_materials"
        | "edit_material" => Some("batch_update_materials"),
        "manage_lights" | "add_light" | "update_light" | "delete_light" | "set_light"
        | "set_lights" | "edit_light" | "edit_lights" | "lights" => Some("manage_lights"),
        "set_environment"
        | "update_environment"
        | "environment"
        | "set_sun"
        | "set_lighting"
        | "set_sky"
        | "set_exposure" => Some("set_environment"),
        "set_camera" | "update_camera" | "camera" | "move_camera" => Some("set_camera"),
        "manage_views" | "save_view" | "select_view" | "views" => Some("manage_views"),
        "set_post_fx" | "post_fx" | "update_post_fx" | "set_post_processing"
        | "post_processing" => Some("set_post_fx"),
        "configure_and_render" | "render" | "set_render" | "render_scene" => {
            Some("configure_and_render")
        }
        "manage_scene" | "scene_tools" | "outliner" | "layers" | "manage_layers"
        | "workspace" => Some("manage_scene"),
        _ => None,
    }
}

/// Normalizes RGB values from `[0..1]`, `[0..255]`, `"#RRGGBB"`, `"#RGB"`, or `{r, g, b}` to `[0.0..=1.0; 3]`.
pub fn normalize_color_rgb(val: &serde_json::Value) -> Option<serde_json::Value> {
    let to_unit = |rgb: [f32; 3]| -> serde_json::Value {
        let scale = if rgb.iter().any(|&v| v > 1.0) {
            255.0
        } else {
            1.0
        };
        json!([
            (rgb[0] / scale).clamp(0.0, 1.0),
            (rgb[1] / scale).clamp(0.0, 1.0),
            (rgb[2] / scale).clamp(0.0, 1.0)
        ])
    };
    if let Some(arr) = val.as_array() {
        if arr.len() >= 3 {
            let r = arr[0].as_f64()? as f32;
            let g = arr[1].as_f64()? as f32;
            let b = arr[2].as_f64()? as f32;
            return Some(to_unit([r, g, b]));
        }
    }
    if let Some(obj) = val.as_object() {
        let r = obj.get("r")?.as_f64()? as f32;
        let g = obj.get("g")?.as_f64()? as f32;
        let b = obj.get("b")?.as_f64()? as f32;
        return Some(to_unit([r, g, b]));
    }
    if let Some(s) = val.as_str() {
        let hex = s.trim().trim_start_matches('#');
        if hex.len() == 6 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()? as f32 / 255.0;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()? as f32 / 255.0;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()? as f32 / 255.0;
            return Some(json!([r, g, b]));
        }
        if hex.len() == 3 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            let mut rgb = [0.0f32; 3];
            for (i, ch) in hex.chars().enumerate() {
                let v = u8::from_str_radix(&format!("{ch}{ch}"), 16).ok()? as f32 / 255.0;
                rgb[i] = v;
            }
            return Some(json!(rgb));
        }
    }
    None
}

fn coerce_bool(val: &serde_json::Value) -> Option<bool> {
    if let Some(b) = val.as_bool() {
        return Some(b);
    }
    if let Some(n) = val.as_i64() {
        return Some(n != 0);
    }
    val.as_str().and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    })
}

fn coerce_number(val: &serde_json::Value) -> Option<serde_json::Value> {
    if val.is_number() {
        return None;
    }
    let s = val.as_str()?.trim();
    if let Ok(i) = s.parse::<i64>() {
        return Some(json!(i));
    }
    if let Ok(f) = s.parse::<f64>() {
        if f.is_finite() {
            return Some(json!(f));
        }
    }
    None
}

fn normalize_object_fields(
    raw: &serde_json::Value,
    aliases: &[(&str, &str)],
    color_keys: &[&str],
    bool_keys: &[&str],
    string_keys: &[&str],
) -> serde_json::Value {
    let Some(src) = raw.as_object() else {
        return raw.clone();
    };
    let mut out = serde_json::Map::new();
    for (k, v) in src {
        let canonical_key = aliases
            .iter()
            .find(|(alias, _)| alias.eq_ignore_ascii_case(k))
            .map(|(_, target)| *target)
            .unwrap_or(k.as_str());
        if out.contains_key(canonical_key) && k != canonical_key {
            continue;
        }
        let mut normalized = v.clone();
        if color_keys.contains(&canonical_key) {
            if let Some(c) = normalize_color_rgb(&normalized) {
                normalized = c;
            }
        } else if bool_keys.contains(&canonical_key) {
            if let Some(b) = coerce_bool(&normalized) {
                normalized = json!(b);
            }
        } else if !string_keys.contains(&canonical_key) {
            if let Some(num) = coerce_number(&normalized) {
                normalized = num;
            }
        }
        out.insert(canonical_key.to_string(), normalized);
    }
    serde_json::Value::Object(out)
}

const MATERIAL_ALIASES: &[(&str, &str)] = &[
    ("name", "material_name"),
    ("material", "material_name"),
    ("id", "material_name"),
    ("color", "albedo"),
    ("base_color", "albedo"),
    ("emissive_rgb", "emissive_color"),
    ("preset", "template_preset"),
];

const MATERIAL_COLORS: &[&str] = &[
    "albedo",
    "emissive_color",
    "attenuation_color",
    "specular_tint",
];
const MATERIAL_BOOLS: &[&str] = &[
    "auto_maps",
    "emissive",
    "emissive_light_only",
    "emissive_cast_shadow",
    "emissive_fixture_visible",
    "cast_shadow",
    "triplanar_uv",
    "double_sided",
    "unlit",
    "uv_flip_h",
    "uv_flip_v",
    "reset_uv",
    "normal_on",
    "rough_on",
    "metal_on",
    "ao_on",
    "depth_on",
    "clear_maps",
];
const MATERIAL_STRINGS: &[&str] = &[
    "material_name",
    "template_preset",
    "library_material",
    "assign_to_layer",
    "detach_from_layer",
];

const LIGHT_ALIASES: &[(&str, &str)] = &[
    ("light_name", "name"),
    ("id", "name"),
    ("type", "kind"),
    ("lumens", "intensity_lumens"),
    ("intensity", "intensity_lumens"),
    ("kelvin", "temperature_kelvin"),
    ("temperature", "temperature_kelvin"),
    ("cct", "temperature_kelvin"),
    ("pos", "position"),
    ("target", "aim_at"),
    ("ies", "ies_profile"),
    ("rgb", "color"),
];

const LIGHT_COLORS: &[&str] = &["color"];
const LIGHT_BOOLS: &[&str] = &[
    "cast_shadow",
    "fixture_visible",
    "light_only",
    "on",
    "link_shared_defs",
    "show_light_source",
];
const LIGHT_STRINGS: &[&str] = &[
    "action",
    "name",
    "kind",
    "ies_profile",
    "group",
    "target_group",
];

const ENV_ALIASES: &[(&str, &str)] = &[
    ("exposure", "exposure_ev"),
    ("ev", "exposure_ev"),
    ("sun_temperature_kelvin", "sun_kelvin"),
    ("kelvin", "sun_kelvin"),
    ("sun_elevation", "sun_elevation_deg"),
    ("sun_azimuth", "sun_azimuth_deg"),
    ("time_of_day", "time_of_day_preset"),
    ("preset", "time_of_day_preset"),
    ("gi_bounce", "bounce_gi"),
    ("gi", "bounce_gi"),
    ("fog", "fog_on"),
    ("clouds", "cloud_on"),
];

const ENV_COLORS: &[&str] = &["custom_sky_color"];
const ENV_BOOLS: &[&str] = &[
    "cloud_on",
    "fog_on",
    "auto_exposure",
    "section_cut_enabled",
    "section_flip",
    "section_show_plane",
    "clear_hdri",
    "soft_shadows",
    "caustics",
];
const ENV_STRINGS: &[&str] = &[
    "time_of_day_preset",
    "sky_mode",
    "cloud_kind",
    "ground_kind",
    "section_axis",
    "shadow_quality",
    "view_preset",
    "hdri_path",
];

const CAMERA_ALIASES: &[(&str, &str)] = &[
    ("fov", "fov_h_deg"),
    ("focal_length", "focal_mm"),
    ("mode", "display_mode"),
];
const CAMERA_BOOLS: &[&str] = &["dof_enabled", "dof_bokeh"];
const CAMERA_STRINGS: &[&str] = &["frame_facade", "display_mode"];

const POSTFX_ALIASES: &[(&str, &str)] = &[
    ("tonemap", "tonemapping"),
    ("bloom", "bloom_intensity"),
    ("saturation", "grade_saturation"),
    ("contrast", "grade_contrast"),
    ("ssao", "ssao_enabled"),
];
const POSTFX_BOOLS: &[&str] = &[
    "grade_enabled",
    "sharpen_enabled",
    "vignette_enabled",
    "grain_enabled",
    "ca_enabled",
    "distortion_enabled",
    "ssao_enabled",
    "dof_enabled",
    "dof_bokeh",
];
const POSTFX_STRINGS: &[&str] = &["tonemapping"];

pub fn parse_tool_call(name: &str, args: &serde_json::Value) -> Result<AiToolCall, String> {
    let raw_lower = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let canonical = canonical_tool_name(name)
        .ok_or_else(|| format!("Unknown AI tool requested: '{name}'"))?;
    match canonical {
        "get_scene_summary" => Ok(AiToolCall::GetSceneSummary),
        "capture_preview" => {
            let include_swatch_hint = args
                .get("include_swatch_hint")
                .and_then(coerce_bool)
                .unwrap_or(false);
            Ok(AiToolCall::CapturePreview { include_swatch_hint })
        }
        "capture_material_swatches" => {
            let max_materials = args
                .get("max_materials")
                .and_then(|v| v.as_u64().or_else(|| coerce_number(v).and_then(|n| n.as_u64())))
                .map(|v| v as usize);
            Ok(AiToolCall::CaptureMaterialSwatches { max_materials })
        }
        "batch_update_materials" => {
            let arr = if let Some(list) = args
                .get("updates")
                .or_else(|| args.get("materials"))
                .or_else(|| args.get("items"))
                .and_then(|v| v.as_array())
            {
                list.clone()
            } else if let Some(list) = args.as_array() {
                list.clone()
            } else if args.is_object() {
                vec![args.clone()]
            } else {
                return Err("batch_update_materials requires 'updates' array".to_string());
            };
            let normalized: Vec<serde_json::Value> = arr
                .iter()
                .map(|item| {
                    normalize_object_fields(
                        item,
                        MATERIAL_ALIASES,
                        MATERIAL_COLORS,
                        MATERIAL_BOOLS,
                        MATERIAL_STRINGS,
                    )
                })
                .collect();
            let updates: Vec<MaterialPatch> = serde_json::from_value(serde_json::Value::Array(normalized))
                .map_err(|e| format!("Invalid batch_update_materials args: {e}"))?;
            Ok(AiToolCall::BatchUpdateMaterials { updates })
        }
        "manage_lights" => {
            let inferred_action = match raw_lower.as_str() {
                "add_light" => Some("add"),
                "update_light" | "set_light" | "edit_light" => Some("update"),
                "delete_light" => Some("delete"),
                _ => None,
            };
            let arr = if let Some(list) = args
                .get("ops")
                .or_else(|| args.get("lights"))
                .or_else(|| args.get("operations"))
                .and_then(|v| v.as_array())
            {
                list.clone()
            } else if let Some(list) = args.as_array() {
                list.clone()
            } else if args.is_object() {
                vec![args.clone()]
            } else {
                return Err("manage_lights requires 'ops' array".to_string());
            };
            let normalized: Vec<serde_json::Value> = arr
                .iter()
                .map(|item| {
                    let mut v = normalize_object_fields(
                        item,
                        LIGHT_ALIASES,
                        LIGHT_COLORS,
                        LIGHT_BOOLS,
                        LIGHT_STRINGS,
                    );
                    if let (Some(action), Some(obj)) = (inferred_action, v.as_object_mut()) {
                        if !obj.contains_key("action") {
                            obj.insert("action".to_string(), json!(action));
                        }
                    }
                    v
                })
                .collect();
            let ops: Vec<LightOp> = serde_json::from_value(serde_json::Value::Array(normalized))
                .map_err(|e| format!("Invalid manage_lights args: {e}"))?;
            Ok(AiToolCall::ManageLights { ops })
        }
        "set_environment" => {
            let mut normalized = normalize_object_fields(
                args,
                ENV_ALIASES,
                ENV_COLORS,
                ENV_BOOLS,
                ENV_STRINGS,
            );
            if let Some(obj) = normalized.as_object_mut() {
                if let Some(axis_idx) = obj.get("section_axis").and_then(|v| v.as_i64()) {
                    let axis = match axis_idx {
                        0 => "X",
                        1 => "Y",
                        _ => "Z",
                    };
                    obj.insert("section_axis".to_string(), json!(axis));
                }
            }
            let patch: EnvironmentPatch = serde_json::from_value(normalized)
                .map_err(|e| format!("Invalid set_environment args: {e}"))?;
            Ok(AiToolCall::SetEnvironment(patch))
        }
        "set_camera" => {
            let normalized = normalize_object_fields(
                args,
                CAMERA_ALIASES,
                &[],
                CAMERA_BOOLS,
                CAMERA_STRINGS,
            );
            let patch: CameraPatch = serde_json::from_value(normalized)
                .map_err(|e| format!("Invalid set_camera args: {e}"))?;
            Ok(AiToolCall::SetCamera(patch))
        }
        "manage_views" => {
            let mut v = args.clone();
            if let Some(obj) = v.as_object_mut() {
                if !obj.contains_key("action") {
                    if raw_lower == "save_view" {
                        obj.insert("action".to_string(), json!("save_view"));
                    } else if raw_lower == "select_view" {
                        obj.insert("action".to_string(), json!("select_view"));
                    }
                }
            }
            let op: ViewOp = serde_json::from_value(v)
                .map_err(|e| format!("Invalid manage_views args: {e}"))?;
            Ok(AiToolCall::ManageViews(op))
        }
        "set_post_fx" => {
            let normalized = normalize_object_fields(
                args,
                POSTFX_ALIASES,
                &[],
                POSTFX_BOOLS,
                POSTFX_STRINGS,
            );
            let patch: PostFxPatch = serde_json::from_value(normalized)
                .map_err(|e| format!("Invalid set_post_fx args: {e}"))?;
            Ok(AiToolCall::SetPostFx(patch))
        }
        "configure_and_render" => {
            let normalized = normalize_object_fields(
                args,
                &[("spp", "studio_spp")],
                &[],
                &[
                    "denoise",
                    "export_exr",
                    "export_mat_id",
                    "export_depth",
                    "transparent_bg",
                    "live_pt_enabled",
                    "watermark_enabled",
                ],
                &[
                    "engine",
                    "resolution",
                    "quality",
                    "action",
                    "render_mode",
                    "aspect_ratio",
                    "watermark_text",
                ],
            );
            let patch: RenderPatch = serde_json::from_value(normalized)
                .map_err(|e| format!("Invalid configure_and_render args: {e}"))?;
            Ok(AiToolCall::ConfigureAndRender(patch))
        }
        "manage_scene" => {
            let normalized = normalize_object_fields(
                args,
                &[("grid", "composition_grid"), ("mode", "display_mode")],
                &[],
                &[
                    "show_light_source",
                    "render_frame_visible",
                    "clear_tour",
                ],
                &[
                    "display_mode",
                    "composition_grid",
                    "add_tour_waypoint",
                    "camera_move_template",
                ],
            );
            let op: SceneOp = serde_json::from_value(normalized)
                .map_err(|e| format!("Invalid manage_scene args: {e}"))?;
            Ok(AiToolCall::ManageScene(op))
        }
        other => Err(format!("Unknown AI tool requested: '{other}'")),
    }
}

/// Complete list of 12 internal scene control tools exposed to connected AI models.
pub fn all_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "get_scene_summary",
            description: "Inspect building AABB bounds (meters, Y-up), ground elevation, current camera, sun/exposure/environment, materials list, and light list.",
            parameters: json!({
                "type": "object",
                "properties": {}
            }),
        },
        ToolDefinition {
            name: "capture_preview",
            description: "Capture a fresh viewport preview image plus exact HDR/sRGB photometric telemetry (p5/p50/p95 luma, clipped %, crushed %, warm/cool bias, vertical tilt).",
            parameters: json!({
                "type": "object",
                "properties": {
                    "include_swatch_hint": { "type": "boolean" }
                }
            }),
        },
        ToolDefinition {
            name: "capture_material_swatches",
            description: "Generate a labeled texture contact sheet (M01, M02, ...) and texture statistics (mean color, edge density, signage detection, orientation hint) to visually identify materials.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "max_materials": { "type": "integer", "minimum": 1, "maximum": 36 }
                }
            }),
        },
        ToolDefinition {
            name: "batch_update_materials",
            description: "Update PBR material parameters, auto-maps, UV transforms, or apply Arch:* presets / library materials across one or more materials atomically.",
            parameters: json!({
                "type": "object",
                "required": ["updates"],
                "properties": {
                    "updates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["material_name"],
                            "properties": {
                                "material_name": { "type": "string" },
                                "albedo": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "roughness": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "metallic": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "ior": { "type": "number", "minimum": 1.0, "maximum": 2.6 },
                                "transmission": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "subsurface": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "clearcoat": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "opacity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "alpha_mask": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "specular": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "normal_strength": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                                "ao_strength": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                                "auto_maps": { "type": "boolean" },
                                "emissive": { "type": "boolean" },
                                "emissive_intensity": { "type": "number", "minimum": 0.0 },
                                "emissive_color": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "uv_scale": { "type": "number", "minimum": 0.05, "maximum": 20.0 },
                                "uv_rotate_deg": { "type": "number" },
                                "template_preset": { "type": "string", "description": "Arch:Concrete, Arch:OakWood, Arch:Marble, Arch:Brick, Arch:Aluminum, Arch:LowEGlass, Arch:Plaster, Arch:Slate, Subsurface scattering, Transparent, Water, Flowing Water, Car Paint, Displacement, Cloth, Custom Alpha, Multimedia, Foliage, Grass" },
                                "library_material": { "type": "string" },
                                "emissive_light_only": { "type": "boolean" },
                                "emissive_cast_shadow": { "type": "boolean" },
                                "emissive_range": { "type": "number", "minimum": 0.5 },
                                "emissive_fixture_visible": { "type": "boolean" },
                                "cast_shadow": { "type": "boolean" },
                                "triplanar_uv": { "type": "boolean" },
                                "edge_bevel_mm": { "type": "number", "minimum": 0.0, "maximum": 25.0 },
                                "double_sided": { "type": "boolean" },
                                "thickness": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "attenuation_color": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "attenuation_distance": { "type": "number", "minimum": 0.1, "maximum": 20.0 },
                                "anisotropy_strength": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "anisotropy_rotation_deg": { "type": "number" },
                                "specular_tint": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "unlit": { "type": "boolean" },
                                "parallax_scale": { "type": "number", "minimum": 0.0, "maximum": 0.2 },
                                "uv_stretch": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                                "uv_offset": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                                "uv_flip_h": { "type": "boolean" },
                                "uv_flip_v": { "type": "boolean" },
                                "reset_uv": { "type": "boolean" },
                                "normal_on": { "type": "boolean" },
                                "rough_on": { "type": "boolean" },
                                "metal_on": { "type": "boolean" },
                                "ao_on": { "type": "boolean" },
                                "depth_on": { "type": "boolean" },
                                "metal_strength": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                                "rough_strength": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                                "clear_maps": { "type": "boolean" },
                                "template_flow_speed": { "type": "number", "minimum": 0.0, "maximum": 5.0 },
                                "assign_to_layer": { "type": "string" },
                                "detach_from_layer": { "type": "string" }
                            }
                        }
                    }
                }
            }),
        },
        ToolDefinition {
            name: "manage_lights",
            description: "Add, update, aim, or delete physical architectural lights (Point, Spot, Rect, Strip, Disc) using physical lumens and Kelvin.",
            parameters: json!({
                "type": "object",
                "required": ["ops"],
                "properties": {
                    "ops": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["action"],
                            "properties": {
                                "action": { "type": "string", "enum": ["add", "update", "delete", "clear_non_synced"] },
                                "name": { "type": "string" },
                                "kind": { "type": "string", "enum": ["Point", "Spot", "Rect", "Strip", "Disc"] },
                                "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "screen_uv": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Normalized [u, v] in 0..1 inside the active viewport; raycasts the visible surface + normal * surface_offset_m." },
                                "surface_offset_m": { "type": "number", "description": "Offset along hit normal when placing via screen_uv (default 0.06m)." },
                                "aim_at": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "direction": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "right_axis": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "group": { "type": "string" },
                                "target_group": { "type": "string" },
                                "link_shared_defs": { "type": "boolean" },
                                "show_light_source": { "type": "boolean" },
                                "temperature_kelvin": { "type": "number", "minimum": 1800, "maximum": 12000 },
                                "color": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                                "intensity_lumens": { "type": "number", "minimum": 0.0 },
                                "range": { "type": "number", "minimum": 0.5 },
                                "size": { "type": "number", "minimum": 0.02 },
                                "inner_angle_deg": { "type": "number", "minimum": 1.0, "maximum": 85.0 },
                                "outer_angle_deg": { "type": "number", "minimum": 5.0, "maximum": 89.0 },
                                "cast_shadow": { "type": "boolean" },
                                "fixture_visible": { "type": "boolean" },
                                "light_only": { "type": "boolean" },
                                "on": { "type": "boolean" },
                                "ies_profile": { "type": "string", "description": "Built-in IES IDs: preset:downlight_45, preset:wall_washer, preset:narrow_spot_20, preset:wide_flood_80, preset:double_cone, or .ies file path." }
                            }
                        }
                    }
                }
            }),
        },
        ToolDefinition {
            name: "set_environment",
            description: "Adjust sun azimuth/elevation/kelvin, time-of-day preset, sky mood, clouds, height fog, ground material, exposure EV, auto-exposure, and shadow brightness.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "sun_azimuth_deg": { "type": "number" },
                    "sun_elevation_deg": { "type": "number", "minimum": -30.0, "maximum": 90.0 },
                    "sun_intensity": { "type": "number", "minimum": 0.0 },
                    "sun_kelvin": { "type": "number", "minimum": 1800, "maximum": 12000 },
                    "north_offset_deg": { "type": "number" },
                    "time_of_day_preset": { "type": "string", "enum": ["Noon", "Blazing", "Overcast", "Dusk", "Night"] },
                    "sky_mode": { "type": "string", "enum": ["GeoSky", "Custom", "Hdri"] },
                    "custom_sky_color": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "hdri_path": { "type": "string" },
                    "clear_hdri": { "type": "boolean" },
                    "env_intensity": { "type": "number", "minimum": 0.05, "maximum": 4.0 },
                    "cloud_on": { "type": "boolean" },
                    "cloud_kind": { "type": "string", "enum": ["Cumulus", "Stratus", "Cirrus", "Nimbus"] },
                    "cloud_amount": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "mid_clouds": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "cirrus": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "random_seed": { "type": "integer" },
                    "fog_on": { "type": "boolean" },
                    "fog_density": { "type": "number", "minimum": 0.0, "maximum": 0.05 },
                    "ground_kind": { "type": "string", "enum": ["Grass", "PlainWhite", "Gravel", "Grey", "Water"] },
                    "ground_brightness": { "type": "number", "minimum": 0.5, "maximum": 2.0 },
                    "exposure_ev": { "type": "number", "minimum": -5.0, "maximum": 5.0 },
                    "auto_exposure": { "type": "boolean" },
                    "auto_exposure_max_boost": { "type": "number", "minimum": 0.0, "maximum": 10.0 },
                    "shadow_brightness": { "type": "number", "minimum": 0.0, "maximum": 5.0 },
                    "shadow_quality": { "type": "string", "enum": ["Off", "Draft", "Medium", "On"] },
                    "soft_shadows": { "type": "boolean" },
                    "view_preset": { "type": "string", "enum": ["Draft", "Balanced", "High"] },
                    "caustics": { "type": "boolean" },
                    "bounce_gi": { "type": "number", "minimum": 0.0, "maximum": 2.5 },
                    "section_cut_enabled": { "type": "boolean" },
                    "section_axis": { "type": "string", "enum": ["X", "Y", "Z"] },
                    "section_offset": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "section_flip": { "type": "boolean" },
                    "section_show_plane": { "type": "boolean" }
                }
            }),
        },
        ToolDefinition {
            name: "set_camera",
            description: "Position/frame camera with explicit eye & target OR architectural facade preset (Hero, ThreeQuarterLeft, ThreeQuarterRight, Front, etc.) with focal length, TwoPoint, and vertical_shift.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "eye": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "target": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "frame_facade": { "type": "string", "enum": ["Hero", "Front", "Back", "Left", "Right", "ThreeQuarterLeft", "ThreeQuarterRight"] },
                    "eye_height_m": { "type": "number", "minimum": 0.5, "maximum": 30.0 },
                    "fov_h_deg": { "type": "number", "minimum": 15.0, "maximum": 120.0 },
                    "focal_mm": { "type": "number", "minimum": 14.0, "maximum": 200.0 },
                    "display_mode": { "type": "string", "enum": ["Perspective", "TwoPoint", "Parallel"] },
                    "vertical_shift": { "type": "number", "minimum": -0.5, "maximum": 0.5 },
                    "dof_enabled": { "type": "boolean" },
                    "dof_bokeh": { "type": "boolean" },
                    "dof_focal_distance": { "type": "number", "minimum": 0.2 },
                    "dof_aperture_f_stops": { "type": "number", "minimum": 1.0, "maximum": 16.0 }
                }
            }),
        },
        ToolDefinition {
            name: "manage_views",
            description: "Save, update, delete, or queue named camera+look views.",
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["save_view", "select_view", "add_to_queue", "update_view", "delete_view"] },
                    "name": { "type": "string" }
                }
            }),
        },
        ToolDefinition {
            name: "set_post_fx",
            description: "Configure Tonemap (AgX/ACES Fitted/Reinhard), Bloom, Color Grade, Sharpen, Vignette, Grain, Chromatic Aberration, Lens Distortion, SSAO, and DOF.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "tonemapping": { "type": "string", "enum": ["AgX", "ACES Fitted", "Reinhard", "None"] },
                    "bloom_intensity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "grade_enabled": { "type": "boolean" },
                    "grade_saturation": { "type": "number", "minimum": 0.0, "maximum": 2.0 },
                    "grade_contrast": { "type": "number", "minimum": 0.5, "maximum": 2.0 },
                    "sharpen_enabled": { "type": "boolean" },
                    "sharpen_amount": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "vignette_enabled": { "type": "boolean" },
                    "vignette_intensity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "vignette_radius": { "type": "number", "minimum": 0.1, "maximum": 2.0 },
                    "grain_enabled": { "type": "boolean" },
                    "grain_amount": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "ca_enabled": { "type": "boolean" },
                    "ca_intensity": { "type": "number", "minimum": 0.0, "maximum": 0.1 },
                    "distortion_enabled": { "type": "boolean" },
                    "distortion_intensity": { "type": "number", "minimum": -1.0, "maximum": 1.0 },
                    "ssao_enabled": { "type": "boolean" },
                    "ssao_radius": { "type": "number", "minimum": 0.1, "maximum": 2.0 },
                    "ssao_quality": { "type": "integer", "minimum": 0, "maximum": 3 },
                    "dof_enabled": { "type": "boolean" },
                    "dof_bokeh": { "type": "boolean" },
                    "dof_focal_distance": { "type": "number", "minimum": 0.2 },
                    "dof_aperture_f_stops": { "type": "number", "minimum": 1.0, "maximum": 16.0 }
                }
            }),
        },
        ToolDefinition {
            name: "configure_and_render",
            description: "Set render engine, resolution, aspect ratio, quality/SPP, max bounces, live PT, OIDN denoise, render elements, watermark, and trigger render or queue.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "engine": { "type": "string", "enum": ["RealtimeTiled", "StudioPathTrace"] },
                    "resolution": { "type": "string", "enum": ["FollowWindow", "720p", "1080p", "2K", "4K"] },
                    "quality": { "type": "string", "enum": ["Medium", "High", "Ultra"] },
                    "studio_spp": { "type": "integer", "minimum": 8, "maximum": 512 },
                    "max_bounces": { "type": "integer", "minimum": 2, "maximum": 12 },
                    "live_pt_enabled": { "type": "boolean" },
                    "render_mode": { "type": "string", "enum": ["Image", "Panorama", "Video"] },
                    "aspect_ratio": { "type": "string", "enum": ["Original", "16:9", "4:3", "3:2", "1:1", "9:16"] },
                    "denoise": { "type": "boolean" },
                    "export_exr": { "type": "boolean" },
                    "export_mat_id": { "type": "boolean" },
                    "export_depth": { "type": "boolean" },
                    "transparent_bg": { "type": "boolean" },
                    "watermark_enabled": { "type": "boolean" },
                    "watermark_text": { "type": "string" },
                    "watermark_opacity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "action": { "type": "string", "enum": ["configure_only", "render_now", "queue_current_view", "start_queue"] }
                }
            }),
        },
        ToolDefinition {
            name: "manage_scene",
            description: "Control layers/objects visibility & locking, display modes (Light clay, Grid), composition overlays, gizmo/source visibility, and tour waypoints.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "hide_layers": { "type": "array", "items": { "type": "string" } },
                    "show_layers": { "type": "array", "items": { "type": "string" } },
                    "hide_objects": { "type": "array", "items": { "type": "string" } },
                    "show_objects": { "type": "array", "items": { "type": "string" } },
                    "lock_objects": { "type": "array", "items": { "type": "string" } },
                    "unlock_objects": { "type": "array", "items": { "type": "string" } },
                    "display_mode": { "type": "string", "enum": ["Perspective", "TwoPoint", "Parallel", "Light", "Grid"] },
                    "composition_grid": { "type": "string", "enum": ["Off", "RuleOfThirds", "GoldenRatio", "Diagonal", "Crosshair"] },
                    "show_light_source": { "type": "boolean" },
                    "render_frame_visible": { "type": "boolean" },
                    "add_tour_waypoint": { "type": "string" },
                    "clear_tour": { "type": "boolean" },
                    "camera_move_template": { "type": "string" }
                }
            }),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_11_tools_have_definitions_and_parse_roundtrip() {
        let defs = all_tool_definitions();
        assert_eq!(defs.len(), 11);

        let samples = vec![
            ("get_scene_summary", json!({})),
            ("capture_preview", json!({"include_swatch_hint": true})),
            ("capture_material_swatches", json!({"max_materials": 16})),
            ("batch_update_materials", json!({"updates":[{"material_name":"M01","roughness":0.65}]})),
            ("manage_lights", json!({"ops":[{"action":"add","name":"KeyDownlight","kind":"Disc","position":[0.0,3.0,0.0],"screen_uv":[0.5,0.2],"temperature_kelvin":3000.0,"intensity_lumens":1500.0}]})),
            ("set_environment", json!({"time_of_day_preset":"Dusk","exposure_ev":0.3,"soft_shadows":true})),
            ("set_camera", json!({"frame_facade":"Hero","display_mode":"TwoPoint","vertical_shift":0.12})),
            ("manage_views", json!({"action":"save_view","name":"AI Hero"})),
            ("set_post_fx", json!({"tonemapping":"AgX","bloom_intensity":0.22,"distortion_enabled":false})),
            ("configure_and_render", json!({"engine":"StudioPathTrace","resolution":"1080p","quality":"Medium","max_bounces":6,"action":"configure_only"})),
            ("manage_scene", json!({"display_mode":"Light","composition_grid":"RuleOfThirds","show_light_source":true})),
        ];

        for (name, args) in samples {
            let parsed = parse_tool_call(name, &args).unwrap();
            assert_eq!(parsed.name(), name);
        }
    }

    #[test]
    fn forgiving_aliases_colors_and_extended_fields_parse() {
        let mat = parse_tool_call(
            "set_materials",
            &json!({
                "name": "M01",
                "color": "#ff8000",
                "roughness": "0.35",
                "triplanar_uv": "true",
                "edge_bevel_mm": "2.5",
                "double_sided": true,
                "emissive_light_only": true,
                "emissive_cast_shadow": false,
                "cast_shadow": false
            }),
        )
        .unwrap();
        match mat {
            AiToolCall::BatchUpdateMaterials { updates } => {
                assert_eq!(updates.len(), 1);
                assert_eq!(updates[0].material_name, "M01");
                let albedo = updates[0].albedo.unwrap();
                assert!((albedo[0] - 1.0).abs() < 1e-3);
                assert!((albedo[1] - 128.0 / 255.0).abs() < 1e-2);
                assert!((updates[0].roughness.unwrap() - 0.35).abs() < 1e-4);
                assert_eq!(updates[0].triplanar_uv, Some(true));
                assert_eq!(updates[0].edge_bevel_mm, Some(2.5));
                assert_eq!(updates[0].double_sided, Some(true));
                assert_eq!(updates[0].emissive_light_only, Some(true));
                assert_eq!(updates[0].emissive_cast_shadow, Some(false));
                assert_eq!(updates[0].cast_shadow, Some(false));
            }
            _ => panic!("expected BatchUpdateMaterials"),
        }

        let light = parse_tool_call(
            "add_light",
            &json!({
                "light_name": "Ceiling Cove",
                "type": "Strip",
                "pos": [0.0, 2.7, 0.0],
                "lumens": "3200",
                "kelvin": 3000,
                "rgb": [255, 220, 180],
                "ies": "downlight_wide"
            }),
        )
        .unwrap();
        match light {
            AiToolCall::ManageLights { ops } => {
                assert_eq!(ops.len(), 1);
                assert_eq!(ops[0].action, "add");
                assert_eq!(ops[0].name, "Ceiling Cove");
                assert_eq!(ops[0].kind.as_deref(), Some("Strip"));
                assert_eq!(ops[0].intensity_lumens, Some(3200.0));
                assert_eq!(ops[0].ies_profile.as_deref(), Some("downlight_wide"));
                let c = ops[0].color.unwrap();
                assert!((c[0] - 1.0).abs() < 1e-3);
                assert!((c[1] - 220.0 / 255.0).abs() < 1e-3);
            }
            _ => panic!("expected ManageLights"),
        }

        let env = parse_tool_call(
            "set_exposure",
            &json!({
                "exposure": "0.45",
                "sun_temperature_kelvin": 5200,
                "bounce_gi": 1.35,
                "section_cut_enabled": true,
                "section_axis": 1,
                "section_offset": 1.2
            }),
        )
        .unwrap();
        match env {
            AiToolCall::SetEnvironment(p) => {
                assert_eq!(p.exposure_ev, Some(0.45));
                assert_eq!(p.sun_kelvin, Some(5200.0));
                assert_eq!(p.bounce_gi, Some(1.35));
                assert_eq!(p.section_cut_enabled, Some(true));
                assert_eq!(p.section_axis.as_deref(), Some("Y"));
                assert_eq!(p.section_offset, Some(1.2));
            }
            _ => panic!("expected SetEnvironment"),
        }
    }
}
