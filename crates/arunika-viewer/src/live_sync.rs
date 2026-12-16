//! SketchUp 2022+ Live Sync (Enscape-style) — Bidirectional TCP + Binary Mesh Streaming + In-Place Zero-Reload Sync.

use crate::arunika_ui::{
    apply_material, exit_render_mode, notify, DisplayMode, MatEntry, MatPart, ModelInfo,
    ModelMaterials, ModelPath, UiState,
};
use crate::{
    combine_metal_roughness_rgba, decode_data_rgba, decode_data_texture_capped,
    decode_texture_with_colorize_capped, effective_texture_max_side, image_cpu_only,
    maybe_downscale, repeat_sampler, sun_az_el_from_direction, sun_cascade_config, EmissiveLight,
    EnvProbe, Ground, GroupRoot, LayerName, MainCamera, ModelMesh, ObjectRoot, OrbitState, Sun,
    SunSettings,
};
use arunika_core::{CameraView, ColorizeMode, CullMode, SceneView, Vec3 as CoreVec3};
use bevy::asset::RenderAssetUsages;
use bevy::ecs::system::SystemParam;
use bevy::light::CascadeShadowConfig;
use bevy::mesh::PrimitiveTopology;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use serde::Deserialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

pub(crate) const LIVE_SYNC_ADDR: &str = "127.0.0.1:47821";
const HEARTBEAT_TIMEOUT_SECS: u64 = 45;
const BIN_MAGIC: &[u8; 4] = b"AKM1";
const BIN_KIND_MESH_PATCH: u8 = 1;
const BIN_KIND_DEF_MESH_PATCH: u8 = 2;
const MAX_BIN_HEADER_BYTES: usize = 65_536;
const MAX_BIN_FLOATS: usize = 8_000_000;
const MAX_DEF_CACHE_BYTES: usize = 256 * 1024 * 1024;
const MAX_TEX_CACHE_BYTES: u64 = 256 * 1024 * 1024;
const FRAME_SYNC_BUDGET_MS: u64 = 8;
const INITIAL_SYNC_BUDGET_MS: u64 = 50;
const INHERITED_MAT_TOKEN: &str = "__arunika_inherited__";
const INHERITED_LAYER_TOKEN: &str = "__arunika_inherited_layer__";

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct LiveSceneCamera {
    pub(crate) eye: [f32; 3],
    pub(crate) target: [f32; 3],
    pub(crate) fov_v_deg: f32,
    #[serde(default = "default_true")]
    pub(crate) perspective: bool,
    #[serde(default)]
    pub(crate) two_point: bool,
    #[serde(default)]
    pub(crate) parallel_height_m: f32,
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct LiveSceneSun {
    pub(crate) direction: [f32; 3],
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct LiveSceneView {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) camera: Option<LiveSceneCamera>,
    #[serde(default)]
    pub(crate) hidden_layers: Vec<String>,
    #[serde(default)]
    pub(crate) sun: Option<LiveSceneSun>,
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct LiveMaterialPayload {
    pub(crate) name: String,
    pub(crate) rgba: [f32; 4],
    #[serde(default = "default_one")]
    pub(crate) alpha: f32,
    #[serde(default)]
    pub(crate) colorized: bool,
    #[serde(default)]
    pub(crate) colorize_type: u32,
    #[serde(default)]
    pub(crate) texture_precolorized: bool,
    #[serde(default)]
    pub(crate) pbr: bool,
    #[serde(default = "default_roughness")]
    pub(crate) roughness: f32,
    #[serde(default)]
    pub(crate) metallic: f32,
    #[serde(default)]
    pub(crate) texture_path: Option<String>,
    #[serde(default)]
    pub(crate) metallic_texture_path: Option<String>,
    #[serde(default)]
    pub(crate) roughness_texture_path: Option<String>,
    #[serde(default)]
    pub(crate) normal_texture_path: Option<String>,
    #[serde(default = "default_one")]
    pub(crate) normal_scale: f32,
    #[serde(default = "default_true")]
    pub(crate) normal_flip_green: bool,
    #[serde(default)]
    pub(crate) ao_texture_path: Option<String>,
    #[serde(default = "default_one")]
    pub(crate) ao_strength: f32,
    #[serde(default = "default_cull")]
    pub(crate) cull: String,
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct LiveLightPayload {
    pub(crate) light_key: String,
    #[serde(default)]
    pub(crate) definition_key: Option<String>,
    #[serde(default)]
    pub(crate) definition_name: Option<String>,
    #[serde(default)]
    pub(crate) name: String,
    #[serde(default = "default_light_kind")]
    pub(crate) kind: String,
    pub(crate) position: [f32; 3],
    #[serde(default = "default_skp_down")]
    pub(crate) direction: [f32; 3],
    #[serde(default)]
    pub(crate) right_axis: Option<[f32; 3]>,
    #[serde(default = "default_light_color")]
    pub(crate) color: [f32; 3],
    #[serde(default = "default_light_kelvin")]
    pub(crate) temperature_kelvin: f32,
    #[serde(default = "default_light_intensity")]
    pub(crate) intensity: f32,
    #[serde(default = "default_light_range")]
    pub(crate) range: f32,
    #[serde(default = "default_light_size")]
    pub(crate) size: f32,
    #[serde(default)]
    pub(crate) inner_angle_deg: f32,
    #[serde(default = "default_light_outer")]
    pub(crate) outer_angle_deg: f32,
    #[serde(default = "default_true")]
    pub(crate) on: bool,
    #[serde(default)]
    pub(crate) fixture_visible: bool,
    #[serde(default)]
    pub(crate) cast_shadow: bool,
    #[serde(default)]
    pub(crate) light_only: bool,
    #[serde(default = "default_layer_name")]
    pub(crate) layer: String,
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct NodeTransformItem {
    pub(crate) node_key: String,
    pub(crate) skp_matrix: [f32; 16],
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct NodeVisibilityItem {
    pub(crate) node_key: String,
    pub(crate) hidden: bool,
}

#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LiveHidden(pub(crate) bool);

#[derive(Debug, Clone)]
pub(crate) struct PreparedSkpMesh {
    pub(crate) mesh: Mesh,
    pub(crate) tri_count: usize,
    pub(crate) local_bounds: Option<(Vec3, Vec3)>,
    pub(crate) uv_base: Vec<[f32; 2]>,
    pub(crate) cpu_bytes: usize,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum LiveSyncMsg {
    Hello {
        client: String,
        #[allow(dead_code)]
        #[serde(default = "default_proto")]
        protocol_version: u32,
        #[allow(dead_code)]
        #[serde(default)]
        model_id: String,
        #[serde(default)]
        model_name: String,
        #[serde(default)]
        model_path: Option<String>,
        #[serde(default)]
        pid: Option<u32>,
    },
    Ping {
        #[serde(default)]
        client: Option<String>,
        #[serde(default)]
        seq: Option<u64>,
    },
    SketchupQuit {
        #[allow(dead_code)]
        #[serde(default)]
        pid: Option<u32>,
    },
    Disconnect,
    SyncState {
        paused: bool,
        #[serde(default)]
        camera_sync: bool,
        #[serde(default = "default_true")]
        sun_sync: bool,
    },
    CameraSync {
        enabled: bool,
    },
    SunSync {
        enabled: bool,
    },
    Camera {
        eye: [f32; 3],
        target: [f32; 3],
        fov_v_deg: f32,
        #[serde(default = "default_true")]
        perspective: bool,
        #[serde(default)]
        two_point: bool,
        #[serde(default)]
        parallel_height_m: f32,
    },
    SunUpdate {
        direction: [f32; 3],
        #[serde(default)]
        north_deg: f32,
        #[serde(default)]
        city: String,
        #[serde(default)]
        shadow_time_unix: Option<i64>,
        #[serde(default)]
        tz_offset_h: f64,
        #[allow(dead_code)]
        #[serde(default = "default_true")]
        display_shadows: bool,
    },
    LayerStates {
        #[serde(default)]
        layers: Vec<String>,
        #[serde(default)]
        hidden_layers: Vec<String>,
    },
    ScenesSync {
        #[serde(default)]
        scenes: Vec<LiveSceneView>,
        #[serde(default)]
        selected_scene: Option<usize>,
    },
    SceneBegin {
        name: String,
        #[serde(default)]
        model_id: String,
        #[serde(default)]
        model_path: Option<String>,
        #[serde(default)]
        total_nodes: usize,
        #[serde(default)]
        preserve_material_overrides: bool,
    },
    SceneProgress {
        done: usize,
        total: usize,
    },
    SceneCommit {
        name: String,
        #[serde(default)]
        seq: Option<u64>,
    },
    UpdateBegin {
        #[allow(dead_code)]
        #[serde(default)]
        seq: Option<u64>,
    },
    UpdateCommit {
        #[serde(default)]
        seq: Option<u64>,
    },
    MaterialDef(LiveMaterialPayload),
    MaterialDelta(LiveMaterialPayload),
    NodeClear {
        node_key: String,
        #[serde(default)]
        name: String,
        #[serde(default)]
        is_group: bool,
        #[serde(default)]
        skp_matrix: Option<[f32; 16]>,
    },
    NodeTransform {
        node_key: String,
        skp_matrix: [f32; 16],
    },
    NodeTransforms {
        items: Vec<NodeTransformItem>,
    },
    NodeVisibilities {
        items: Vec<NodeVisibilityItem>,
    },
    NodeRemove {
        node_key: String,
    },
    NodeRemovePrefix {
        prefix: String,
    },
    MeshPatch {
        node_key: String,
        name: String,
        #[serde(default = "default_true")]
        replace_node: bool,
        #[serde(default = "default_mat_name")]
        material: String,
        #[serde(default = "default_layer_name")]
        layer: String,
        #[serde(default = "default_cull")]
        cull: String,
        positions: Vec<f32>,
        normals: Vec<f32>,
        uvs: Vec<f32>,
    },
    DefMeshClear {
        def_key: String,
        #[serde(default)]
        rev: u64,
    },
    DefMeshPatch {
        def_key: String,
        #[serde(default)]
        rev: u64,
        #[serde(default = "default_mat_name")]
        material: String,
        #[serde(default = "default_layer_name")]
        layer: String,
        #[serde(default = "default_cull")]
        cull: String,
        positions: Vec<f32>,
        normals: Vec<f32>,
        uvs: Vec<f32>,
    },
    InstanceUpsert {
        node_key: String,
        def_key: String,
        #[allow(dead_code)]
        #[serde(default)]
        rev: u64,
        #[serde(default)]
        name: String,
        #[serde(default)]
        is_group: bool,
        skp_matrix: [f32; 16],
        #[serde(default)]
        inherited_mat: Option<String>,
        #[serde(default = "default_layer_name")]
        inherited_layer: String,
        #[serde(default)]
        hidden: bool,
    },
    LightUpsert(LiveLightPayload),
    LightRemove {
        light_key: String,
    },
    LightsClear,
    #[serde(skip)]
    PreparedMeshPatch {
        node_key: String,
        name: String,
        replace_node: bool,
        material: String,
        layer: String,
        cull: String,
        prepared: Option<PreparedSkpMesh>,
    },
    #[serde(skip)]
    PreparedDefMeshPatch {
        def_key: String,
        rev: u64,
        material: String,
        layer: String,
        cull: String,
        prepared: Option<PreparedSkpMesh>,
    },
}

#[derive(Deserialize, Debug, Clone)]
struct BinaryMeshHeader {
    #[serde(default)]
    node_key: String,
    #[serde(default)]
    name: String,
    #[serde(default = "default_true")]
    replace_node: bool,
    #[serde(default)]
    def_key: Option<String>,
    #[serde(default)]
    rev: Option<u64>,
    #[serde(default = "default_mat_name")]
    material: String,
    #[serde(default = "default_layer_name")]
    layer: String,
    #[serde(default = "default_cull")]
    cull: String,
    pos_floats: usize,
    norm_floats: usize,
    uv_floats: usize,
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_roughness() -> f32 {
    0.9
}

fn default_proto() -> u32 {
    2
}

fn default_mat_name() -> String {
    "Default".to_string()
}

fn default_layer_name() -> String {
    "Default".to_string()
}

fn default_cull() -> String {
    "both".to_string()
}

fn default_light_kind() -> String {
    "point".to_string()
}

fn default_skp_down() -> [f32; 3] {
    [0.0, 0.0, -1.0]
}

fn default_light_color() -> [f32; 3] {
    [1.0, 0.95, 0.85]
}

fn default_light_kelvin() -> f32 {
    4000.0
}

fn default_light_intensity() -> f32 {
    500.0
}

fn default_light_range() -> f32 {
    12.0
}

fn default_light_size() -> f32 {
    0.16
}

fn default_light_outer() -> f32 {
    45.0
}

fn parse_cull(s: &str) -> CullMode {
    match s.to_ascii_lowercase().as_str() {
        "front" => CullMode::Front,
        "back" => CullMode::Back,
        _ => CullMode::Both,
    }
}

fn cull_key_suffix(cull: CullMode) -> &'static str {
    match cull {
        CullMode::Both => "both",
        CullMode::Front => "front",
        CullMode::Back => "back",
    }
}

fn read_f32_le_vec<R: Read>(reader: &mut R, float_count: usize) -> std::io::Result<Vec<f32>> {
    if float_count == 0 {
        return Ok(Vec::new());
    }
    if float_count > MAX_BIN_FLOATS {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Binary mesh float count exceeds limit",
        ));
    }
    let mut raw = vec![0u8; float_count * 4];
    reader.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(float_count);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn try_read_binary_frame<R: BufRead>(reader: &mut R) -> std::io::Result<Option<LiveSyncMsg>> {
    loop {
        let peek = reader.fill_buf()?;
        if peek.is_empty() {
            return Ok(None);
        }
        let ws = peek
            .iter()
            .take_while(|&&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            .count();
        if ws > 0 {
            reader.consume(ws);
            continue;
        }
        if peek[0] != BIN_MAGIC[0] {
            return Ok(None);
        }
        break;
    }

    let mut frame_hdr = [0u8; 9];
    reader.read_exact(&mut frame_hdr)?;
    if &frame_hdr[..4] != BIN_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid binary mesh magic",
        ));
    }
    let kind = frame_hdr[4];
    let hdr_len =
        u32::from_le_bytes([frame_hdr[5], frame_hdr[6], frame_hdr[7], frame_hdr[8]]) as usize;
    if hdr_len == 0 || hdr_len > MAX_BIN_HEADER_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "Invalid binary mesh header length",
        ));
    }

    let mut hdr_bytes = vec![0u8; hdr_len];
    reader.read_exact(&mut hdr_bytes)?;
    let meta: BinaryMeshHeader = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let positions = read_f32_le_vec(reader, meta.pos_floats)?;
    let normals = read_f32_le_vec(reader, meta.norm_floats)?;
    let uvs = read_f32_le_vec(reader, meta.uv_floats)?;

    if kind == BIN_KIND_MESH_PATCH {
        Ok(Some(LiveSyncMsg::MeshPatch {
            node_key: meta.node_key,
            name: meta.name,
            replace_node: meta.replace_node,
            material: meta.material,
            layer: meta.layer,
            cull: meta.cull,
            positions,
            normals,
            uvs,
        }))
    } else if kind == BIN_KIND_DEF_MESH_PATCH {
        let def_key = meta.def_key.unwrap_or(meta.node_key);
        Ok(Some(LiveSyncMsg::DefMeshPatch {
            def_key,
            rev: meta.rev.unwrap_or(0),
            material: meta.material,
            layer: meta.layer,
            cull: meta.cull,
            positions,
            normals,
            uvs,
        }))
    } else {
        Ok(None)
    }
}

fn read_next_msg<R: BufRead>(reader: &mut R) -> std::io::Result<Option<LiveSyncMsg>> {
    loop {
        if let Some(msg) = try_read_binary_frame(reader)? {
            return Ok(Some(msg));
        }
        let peek = reader.fill_buf()?;
        if peek.is_empty() {
            return Ok(None);
        }
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(msg) = serde_json::from_str::<LiveSyncMsg>(trimmed) {
            return Ok(Some(msg));
        }
    }
}

#[derive(Component)]
pub(crate) struct LiveSyncNode {
    #[allow(dead_code)]
    pub(crate) node_key: String,
}

#[derive(Component)]
pub(crate) struct LiveSyncNodeRoot {
    #[allow(dead_code)]
    pub(crate) node_key: String,
}

#[derive(Clone, Debug)]
struct LiveNodeRecord {
    root_entity: Entity,
    name: String,
    is_group: bool,
    node_index: usize,
    parts: Vec<(usize, Entity, Handle<Mesh>, String, bool, usize)>,
    tri_count: usize,
    local_bounds: Option<(Vec3, Vec3)>,
    world_transform: Transform,
    hidden: bool,
}

#[derive(Clone, Debug)]
struct CachedDefPart {
    material: String,
    layer: String,
    cull: CullMode,
    mesh: Handle<Mesh>,
    uv_base: Arc<Vec<[f32; 2]>>,
    #[allow(dead_code)]
    uv_owner_attached: bool,
    tri_count: usize,
    local_bounds: Option<(Vec3, Vec3)>,
    #[allow(dead_code)]
    cpu_bytes: usize,
}

#[derive(Clone, Debug)]
struct CachedDef {
    rev: u64,
    parts: Vec<CachedDefPart>,
    total_bytes: usize,
    last_used: u64,
}

type TexCacheKey = (String, &'static str, Option<([u32; 3], u8)>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncTexSlot {
    Base,
    Normal,
    Occlusion,
    MetalRough,
}

#[derive(Clone, Debug)]
struct PendingTexAttach {
    mat_idx: usize,
    slot: SyncTexSlot,
}

struct SyncTexJob {
    key: TexCacheKey,
    path: String,
    metallic_path: Option<String>,
    roughness_path: Option<String>,
    metallic: f32,
    roughness: f32,
    flip_green: bool,
    max_side: u32,
    colorize: Option<([f32; 3], ColorizeMode)>,
    slot: SyncTexSlot,
    stamp: u64,
}

struct SyncTexResult {
    key: TexCacheKey,
    stamp: u64,
    img: Option<Image>,
    metal_src_img: Option<Image>,
    rough_src_img: Option<Image>,
    has_alpha: bool,
    slot: SyncTexSlot,
    byte_len: u64,
}

#[derive(Clone)]
struct MaterialOverrideSnap {
    albedo: [f32; 3],
    opacity: f32,
    roughness: f32,
    metallic: f32,
    transmission: f32,
    subsurface: f32,
    alpha_mask: f32,
    clearcoat: f32,
    ior: f32,
    thickness: f32,
    attenuation_color: [f32; 3],
    attenuation_distance: f32,
    anisotropy_strength: f32,
    anisotropy_rotation_deg: f32,
    specular_tint: [f32; 3],
    specular: f32,
    double_sided: bool,
    unlit: bool,
    parallax_scale: f32,
    normal: f32,
    ao: f32,
    rough_strength: f32,
    metal_strength: f32,
    normal_on: bool,
    normal_flip_y: bool,
    rough_on: bool,
    metal_on: bool,
    ao_on: bool,
    depth_on: bool,
    depth_invert: bool,
    normal_auto: bool,
    rough_auto: bool,
    ao_auto: bool,
    depth_auto: bool,
    base_map_path: Option<String>,
    normal_map_path: Option<String>,
    rough_map_path: Option<String>,
    metal_map_path: Option<String>,
    ao_map_path: Option<String>,
    depth_map_path: Option<String>,
    base_tex: Option<Handle<Image>>,
    base_has_alpha: bool,
    normal_tex: Option<Handle<Image>>,
    normal_src_tex: Option<Handle<Image>>,
    occlusion_tex: Option<Handle<Image>>,
    occlusion_src_tex: Option<Handle<Image>>,
    metal_rough_tex: Option<Handle<Image>>,
    metal_src_tex: Option<Handle<Image>>,
    rough_src_tex: Option<Handle<Image>>,
    depth_tex: Option<Handle<Image>>,
    depth_src_tex: Option<Handle<Image>>,
    depth_invert_applied: bool,
    metal_rough_dirty: bool,
    emissive: bool,
    emissive_intensity: f32,
    emissive_range: f32,
    emissive_light_only: bool,
    emissive_fixture_visible: bool,
    emissive_cast_shadow: bool,
    emissive_color: [f32; 3],
    cast_shadow: bool,
    uv_stretch: [f32; 2],
    uv_offset: [f32; 2],
    uv_rotate_deg: f32,
    tex_scale: f32,
    tex_rot_deg: f32,
    uv_flip_h: bool,
    uv_flip_v: bool,
    triplanar_uv: bool,
    edge_bevel_mm: f32,
    template: String,
    arch_preset: Option<String>,
    user_edited: bool,
}

impl MaterialOverrideSnap {
    fn from_entry(e: &MatEntry) -> Self {
        Self {
            albedo: e.albedo,
            opacity: e.opacity,
            roughness: e.roughness,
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
            specular: e.specular,
            double_sided: e.double_sided,
            unlit: e.unlit,
            parallax_scale: e.parallax_scale,
            normal: e.normal,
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
            normal_auto: e.normal_auto,
            rough_auto: e.rough_auto,
            ao_auto: e.ao_auto,
            depth_auto: e.depth_auto,
            base_map_path: e.base_map_path.clone(),
            normal_map_path: e.normal_map_path.clone(),
            rough_map_path: e.rough_map_path.clone(),
            metal_map_path: e.metal_map_path.clone(),
            ao_map_path: e.ao_map_path.clone(),
            depth_map_path: e.depth_map_path.clone(),
            base_tex: e.base_tex.clone(),
            base_has_alpha: e.base_has_alpha,
            normal_tex: e.normal_tex.clone(),
            normal_src_tex: e.normal_src_tex.clone(),
            occlusion_tex: e.occlusion_tex.clone(),
            occlusion_src_tex: e.occlusion_src_tex.clone(),
            metal_rough_tex: e.metal_rough_tex.clone(),
            metal_src_tex: e.metal_src_tex.clone(),
            rough_src_tex: e.rough_src_tex.clone(),
            depth_tex: e.depth_tex.clone(),
            depth_src_tex: e.depth_src_tex.clone(),
            depth_invert_applied: e.depth_invert_applied,
            metal_rough_dirty: e.metal_rough_dirty,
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
            user_edited: e.user_edited,
        }
    }

    fn apply_to_entry(&self, e: &mut MatEntry) {
        e.albedo = self.albedo;
        e.opacity = self.opacity;
        e.roughness = self.roughness;
        e.metallic = self.metallic;
        e.transmission = self.transmission;
        e.subsurface = self.subsurface;
        e.alpha_mask = self.alpha_mask;
        e.clearcoat = self.clearcoat;
        e.ior = self.ior;
        e.thickness = self.thickness;
        e.attenuation_color = self.attenuation_color;
        e.attenuation_distance = self.attenuation_distance;
        e.anisotropy_strength = self.anisotropy_strength;
        e.anisotropy_rotation_deg = self.anisotropy_rotation_deg;
        e.specular_tint = self.specular_tint;
        e.specular = self.specular;
        e.double_sided = self.double_sided;
        e.unlit = self.unlit;
        e.parallax_scale = self.parallax_scale;
        e.normal = self.normal;
        e.ao = self.ao;
        e.rough_strength = self.rough_strength;
        e.metal_strength = self.metal_strength;
        e.normal_on = self.normal_on;
        e.normal_flip_y = self.normal_flip_y;
        e.rough_on = self.rough_on;
        e.metal_on = self.metal_on;
        e.ao_on = self.ao_on;
        e.depth_on = self.depth_on;
        e.depth_invert = self.depth_invert;
        e.normal_auto = self.normal_auto;
        e.rough_auto = self.rough_auto;
        e.ao_auto = self.ao_auto;
        e.depth_auto = self.depth_auto;
        e.base_map_path = self.base_map_path.clone();
        e.normal_map_path = self.normal_map_path.clone();
        e.rough_map_path = self.rough_map_path.clone();
        e.metal_map_path = self.metal_map_path.clone();
        e.ao_map_path = self.ao_map_path.clone();
        e.depth_map_path = self.depth_map_path.clone();
        if self.base_tex.is_some() || self.base_map_path.is_some() {
            e.base_tex = self.base_tex.clone();
            e.base_has_alpha = self.base_has_alpha;
        }
        if self.normal_tex.is_some() || self.normal_map_path.is_some() || !self.normal_on {
            e.normal_tex = self.normal_tex.clone();
            e.normal_src_tex = self.normal_src_tex.clone();
            e.normal_applied = 1.0;
        }
        if self.occlusion_tex.is_some() || self.ao_map_path.is_some() || !self.ao_on {
            e.occlusion_tex = self.occlusion_tex.clone();
            e.occlusion_src_tex = self.occlusion_src_tex.clone();
            e.ao_applied = 1.0;
        }
        if self.metal_rough_tex.is_some()
            || self.metal_src_tex.is_some()
            || self.rough_src_tex.is_some()
        {
            e.metal_rough_tex = self.metal_rough_tex.clone();
            e.metal_src_tex = self.metal_src_tex.clone();
            e.rough_src_tex = self.rough_src_tex.clone();
            e.metal_rough_dirty = self.metal_rough_dirty;
        }
        if self.depth_tex.is_some() || self.depth_map_path.is_some() {
            e.depth_tex = self.depth_tex.clone();
            e.depth_src_tex = self.depth_src_tex.clone();
            e.depth_invert_applied = self.depth_invert_applied;
        }
        e.emissive = self.emissive;
        e.emissive_intensity = self.emissive_intensity;
        e.emissive_range = self.emissive_range;
        e.emissive_light_only = self.emissive_light_only;
        e.emissive_fixture_visible = self.emissive_fixture_visible;
        e.emissive_cast_shadow = self.emissive_cast_shadow;
        e.emissive_color = self.emissive_color;
        e.cast_shadow = self.cast_shadow;
        e.uv_stretch = self.uv_stretch;
        e.uv_offset = self.uv_offset;
        e.uv_rotate_deg = self.uv_rotate_deg;
        e.tex_scale = self.tex_scale;
        e.tex_rot_deg = self.tex_rot_deg;
        e.uv_flip_h = self.uv_flip_h;
        e.uv_flip_v = self.uv_flip_v;
        e.triplanar_uv = self.triplanar_uv;
        e.edge_bevel_mm = self.edge_bevel_mm;
        e.template = self.template.clone();
        e.arch_preset = self.arch_preset.clone();
        e.user_edited = self.user_edited;
    }
}

/// Translate a Wine-style Windows drive path (e.g. `Z:\tmp\tex.png` or
/// `C:\users\foo\bar.png`) into the matching host Unix path.
pub(crate) fn translate_wine_path_for_unix(
    raw: &str,
    wineprefix: Option<&std::path::Path>,
    home: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    let trimmed = raw.trim();
    let normalized = trimmed.replace('\\', "/");
    let bytes = normalized.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || bytes[2] != b'/' {
        return None;
    }
    let drive = (bytes[0] as char).to_ascii_lowercase();
    let rest = normalized[3..].trim_start_matches('/');
    if drive == 'z' {
        return Some(std::path::PathBuf::from(format!("/{rest}")));
    }
    let prefix = wineprefix
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| home.filter(|h| !h.as_os_str().is_empty()).map(|h| h.join(".wine")))?;
    if drive == 'c' {
        return Some(if rest.is_empty() {
            prefix.join("drive_c")
        } else {
            prefix.join("drive_c").join(rest)
        });
    }
    let dos_drive = prefix.join("dosdevices").join(format!("{drive}:"));
    Some(if rest.is_empty() {
        dos_drive
    } else {
        dos_drive.join(rest)
    })
}

/// Resolve a filesystem path sent by SketchUp Live Sync (converting Wine paths
/// when running natively on Unix).
pub(crate) fn resolve_live_sync_path(raw: &str) -> std::path::PathBuf {
    #[cfg(unix)]
    {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return std::path::PathBuf::new();
        }
        let direct = std::path::PathBuf::from(trimmed);
        if direct.exists() {
            return direct;
        }
        let wineprefix = std::env::var_os("WINEPREFIX").map(std::path::PathBuf::from);
        let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
        if let Some(mapped) = translate_wine_path_for_unix(trimmed, wineprefix.as_deref(), home.as_deref()) {
            return mapped;
        }
        direct
    }
    #[cfg(not(unix))]
    {
        std::path::PathBuf::from(raw)
    }
}

fn paths_match_model(a: &std::path::Path, b: &std::path::Path) -> bool {
    if a.as_os_str().is_empty() || b.as_os_str().is_empty() {
        return false;
    }
    let norm = |p: &std::path::Path| -> String {
        let resolved = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        resolved
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

#[derive(Resource)]
pub(crate) struct LiveSyncState {
    rx: Option<Mutex<mpsc::Receiver<(u64, LiveSyncMsg)>>>,
    pending_msgs: VecDeque<(u64, LiveSyncMsg)>,
    active_conn_id: Option<u64>,
    active_writer: Arc<Mutex<Option<(u64, TcpStream)>>>,
    last_seen: Option<Instant>,
    pub(crate) camera_sync_enabled: bool,
    pub(crate) sun_sync_enabled: bool,
    pub(crate) paused: bool,
    pub(crate) blocking_initial_sync: bool,
    blocking_scene_label: String,
    active_model_id: Option<String>,
    active_model_path: Option<std::path::PathBuf>,
    suppress_next_sun_sync: bool,
    initial_camera_received: bool,
    pending_initial_camera: Option<([f32; 3], [f32; 3], f32, bool, bool, f32)>,
    model_dirty: bool,
    reframe_after_commit: bool,
    node_roots: HashMap<String, LiveNodeRecord>,
    next_node_index: usize,
    mat_index_by_key: HashMap<(String, &'static str), usize>,
    mat_defs: HashMap<String, LiveMaterialPayload>,
    preserved_overrides: HashMap<(String, &'static str), MaterialOverrideSnap>,
    known_layers: Vec<String>,
    /// Cache key -> `(file_stamp, handle, has_alpha, bytes, last_used_seq)`
    tex_cache: HashMap<TexCacheKey, (u64, Handle<Image>, bool, u64, u64)>,
    mr_src_cache: HashMap<TexCacheKey, (u64, Option<Handle<Image>>, Option<Handle<Image>>)>,
    rgba_cache: HashMap<(String, u32), (u64, Option<image::RgbaImage>)>,
    tex_use_seq: u64,
    async_tex_enabled: bool,
    tex_job_tx: Option<Mutex<mpsc::Sender<SyncTexJob>>>,
    tex_res_rx: Option<Mutex<mpsc::Receiver<SyncTexResult>>>,
    pending_tex_keys: HashMap<TexCacheKey, Vec<PendingTexAttach>>,
    def_mesh_cache: HashMap<String, CachedDef>,
    def_cache_bytes: usize,
    def_use_seq: u64,
    last_model_info_rebuild: Option<Instant>,
    live_light_layers: HashMap<String, (String, bool)>,
    last_skp_lights: HashMap<String, crate::lights::LightState>,
    preserved_light_overrides: HashMap<String, crate::lights::LightState>,
    preserve_next_light_overrides: bool,
    last_pushed_arunika_lights: HashMap<String, crate::lights::LightState>,
    pending_auto_config_path: Option<std::path::PathBuf>,
    pending_auto_pbr_mats: Vec<usize>,
    pub(crate) linked_sketchup_pid: Option<u32>,
    pub(crate) launched_by_sketchup: bool,
    disconnect_pid_grace_until: Option<Instant>,
    last_pid_poll: Option<Instant>,
}

impl Default for LiveSyncState {
    fn default() -> Self {
        Self::start_server()
    }
}

impl LiveSyncState {
    pub(crate) fn is_active(&self) -> bool {
        self.active_conn_id.is_some()
            || !self.pending_msgs.is_empty()
            || !self.pending_tex_keys.is_empty()
            || self.blocking_initial_sync
    }

    fn spawn_tex_workers() -> (mpsc::Sender<SyncTexJob>, mpsc::Receiver<SyncTexResult>) {
        let (job_tx, job_rx) = mpsc::channel::<SyncTexJob>();
        let (res_tx, res_rx) = mpsc::channel::<SyncTexResult>();
        let shared_rx = Arc::new(Mutex::new(job_rx));
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);
        for _ in 0..workers {
            let rx_c = Arc::clone(&shared_rx);
            let tx_c = res_tx.clone();
            std::thread::spawn(move || loop {
                let job = {
                    let Ok(guard) = rx_c.lock() else {
                        break;
                    };
                    guard.recv()
                };
                let Ok(job) = job else {
                    break;
                };
                let (img, has_alpha, metal_src_img, rough_src_img) = match job.slot {
                    SyncTexSlot::MetalRough => {
                        let m_rgba = job
                            .metallic_path
                            .as_deref()
                            .filter(|p| !p.is_empty())
                            .map(resolve_live_sync_path)
                            .and_then(|p| std::fs::read(p).ok())
                            .and_then(|b| decode_data_rgba(&b, false))
                            .map(|r| maybe_downscale(r, job.max_side));
                        let r_rgba = job
                            .roughness_path
                            .as_deref()
                            .filter(|p| !p.is_empty())
                            .map(resolve_live_sync_path)
                            .and_then(|p| std::fs::read(p).ok())
                            .and_then(|b| decode_data_rgba(&b, false))
                            .map(|r| maybe_downscale(r, job.max_side));
                        let m_src = m_rgba
                            .as_ref()
                            .map(|r| image_cpu_only(r.clone(), TextureFormat::Rgba8Unorm));
                        let r_src = r_rgba
                            .as_ref()
                            .map(|r| image_cpu_only(r.clone(), TextureFormat::Rgba8Unorm));
                        let combined = combine_metal_roughness_rgba(
                            m_rgba.as_ref(),
                            r_rgba.as_ref(),
                            job.metallic,
                            job.roughness,
                            false,
                            false,
                            1.0,
                            1.0,
                            repeat_sampler(),
                        );
                        (combined, false, m_src, r_src)
                    }
                    _ => match std::fs::read(resolve_live_sync_path(&job.path)).ok() {
                        Some(b) => match job.slot {
                            SyncTexSlot::Base => {
                                match decode_texture_with_colorize_capped(
                                    &b,
                                    repeat_sampler(),
                                    job.max_side,
                                    job.colorize,
                                ) {
                                    Some((i, a)) => (Some(i), a, None, None),
                                    None => (None, false, None, None),
                                }
                            }
                            SyncTexSlot::Normal | SyncTexSlot::Occlusion => (
                                decode_data_texture_capped(
                                    &b,
                                    job.flip_green,
                                    repeat_sampler(),
                                    job.max_side,
                                ),
                                false,
                                None,
                                None,
                            ),
                            SyncTexSlot::MetalRough => unreachable!(),
                        },
                        None => (None, false, None, None),
                    },
                };
                let byte_len = img
                    .as_ref()
                    .and_then(|i| i.data.as_ref().map(|d| d.len() as u64))
                    .unwrap_or(0);
                if tx_c
                    .send(SyncTexResult {
                        key: job.key,
                        stamp: job.stamp,
                        img,
                        metal_src_img,
                        rough_src_img,
                        has_alpha,
                        slot: job.slot,
                        byte_len,
                    })
                    .is_err()
                {
                    break;
                }
            });
        }
        (job_tx, res_rx)
    }

    fn empty() -> Self {
        Self {
            rx: None,
            pending_msgs: VecDeque::new(),
            active_conn_id: None,
            active_writer: Arc::new(Mutex::new(None)),
            last_seen: None,
            camera_sync_enabled: true,
            sun_sync_enabled: true,
            paused: false,
            blocking_initial_sync: false,
            blocking_scene_label: String::new(),
            active_model_id: None,
            active_model_path: None,
            suppress_next_sun_sync: false,
            initial_camera_received: false,
            pending_initial_camera: None,
            model_dirty: false,
            reframe_after_commit: false,
            node_roots: HashMap::new(),
            next_node_index: 0,
            mat_index_by_key: HashMap::new(),
            mat_defs: HashMap::new(),
            preserved_overrides: HashMap::new(),
            known_layers: Vec::new(),
            tex_cache: HashMap::new(),
            mr_src_cache: HashMap::new(),
            rgba_cache: HashMap::new(),
            tex_use_seq: 0,
            async_tex_enabled: false,
            tex_job_tx: None,
            tex_res_rx: None,
            pending_tex_keys: HashMap::new(),
            def_mesh_cache: HashMap::new(),
            def_cache_bytes: 0,
            def_use_seq: 0,
            last_model_info_rebuild: None,
            live_light_layers: HashMap::new(),
            last_skp_lights: HashMap::new(),
            preserved_light_overrides: HashMap::new(),
            preserve_next_light_overrides: false,
            last_pushed_arunika_lights: HashMap::new(),
            pending_auto_config_path: None,
            pending_auto_pbr_mats: Vec::new(),
            linked_sketchup_pid: None,
            launched_by_sketchup: false,
            disconnect_pid_grace_until: None,
            last_pid_poll: None,
        }
    }

    pub(crate) fn start_server() -> Self {
        let (tx, rx) = mpsc::channel::<(u64, LiveSyncMsg)>();
        let active_writer: Arc<Mutex<Option<(u64, TcpStream)>>> = Arc::new(Mutex::new(None));
        let next_conn_id = Arc::new(AtomicU64::new(1));
        let (tex_tx, tex_rx) = Self::spawn_tex_workers();

        match TcpListener::bind(LIVE_SYNC_ADDR) {
            Ok(listener) => {
                let writer_ref = active_writer.clone();
                std::thread::spawn(move || {
                    for stream in listener.incoming().flatten() {
                        let conn_id = next_conn_id.fetch_add(1, Ordering::Relaxed);
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_read_timeout(None);
                        if let Ok(write_clone) = stream.try_clone() {
                            if let Ok(mut guard) = writer_ref.lock() {
                                *guard = Some((conn_id, write_clone));
                            }
                        }
                        let tx_conn = tx.clone();
                        let writer_cleanup = writer_ref.clone();
                        std::thread::spawn(move || {
                            let mut reader = BufReader::with_capacity(262_144, stream);
                            loop {
                                match read_next_msg(&mut reader) {
                                    Ok(Some(msg)) => {
                                        let msg = prepare_live_sync_msg(msg);
                                        if tx_conn.send((conn_id, msg)).is_err() {
                                            break;
                                        }
                                    }
                                    Ok(None) | Err(_) => {
                                        let _ = tx_conn.send((conn_id, LiveSyncMsg::Disconnect));
                                        break;
                                    }
                                }
                            }
                            if let Ok(mut guard) = writer_cleanup.lock() {
                                if matches!(*guard, Some((id, _)) if id == conn_id) {
                                    *guard = None;
                                }
                            }
                        });
                    }
                });
                let mut s = Self::empty();
                s.rx = Some(Mutex::new(rx));
                s.active_writer = active_writer;
                s.async_tex_enabled = true;
                s.tex_job_tx = Some(Mutex::new(tex_tx));
                s.tex_res_rx = Some(Mutex::new(tex_rx));
                s
            }
            Err(_) => Self::empty(),
        }
    }

    #[cfg(test)]
    fn with_test_channel() -> (Self, mpsc::Sender<(u64, LiveSyncMsg)>) {
        let (tx, rx) = mpsc::channel::<(u64, LiveSyncMsg)>();
        let mut s = Self::empty();
        s.rx = Some(Mutex::new(rx));
        (s, tx)
    }

    pub(crate) fn send_command(&self, json_line: &str) {
        if let Ok(mut guard) = self.active_writer.lock() {
            if let Some((_, stream)) = guard.as_mut() {
                let _ = stream.write_all(json_line.as_bytes());
                let _ = stream.write_all(b"\n");
                let _ = stream.flush();
            }
        }
    }

    fn send_ack(&self, seq: Option<u64>) {
        if let Some(s) = seq {
            self.send_command(&format!("{{\"type\":\"ack\",\"seq\":{s}}}"));
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct LiveSyncTransforms<'w, 's> {
    sets: ParamSet<
        'w,
        's,
        (
            Query<'w, 's, &'static mut Transform, (With<Camera3d>, With<MainCamera>)>,
            Query<'w, 's, &'static mut Transform, With<Ground>>,
            Query<'w, 's, &'static mut Transform, With<EnvProbe>>,
            Query<'w, 's, &'static mut Transform, With<LiveSyncNodeRoot>>,
        ),
    >,
}

#[derive(SystemParam)]
pub(crate) struct LiveSyncAssets<'w> {
    std_mats: ResMut<'w, Assets<StandardMaterial>>,
    meshes: ResMut<'w, Assets<Mesh>>,
    images: ResMut<'w, Assets<Image>>,
    model_mats: ResMut<'w, ModelMaterials>,
}

#[derive(SystemParam)]
pub(crate) struct LiveSyncSceneCleanup<'w, 's> {
    model_q: Query<'w, 's, Entity, With<ModelMesh>>,
    object_q: Query<'w, 's, Entity, With<ObjectRoot>>,
    group_q: Query<'w, 's, Entity, With<GroupRoot>>,
    emissive_q: Query<'w, 's, (Entity, &'static EmissiveLight)>,
    sun_q: Query<'w, 's, &'static mut CascadeShadowConfig, With<Sun>>,
}

#[inline]
pub(crate) fn skp_meters_to_bevy(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0], p[2], -p[1])
}

/// Convert a 16-float column-major SketchUp world matrix (translation already in metres)
/// into a Bevy `Transform` via basis conjugation `B * M * B^-1`, where `B` maps
/// SketchUp `(x, y, z)` to Bevy `(x, z, -y)`.
pub(crate) fn skp_matrix_to_bevy_transform(m_cols: &[f32; 16]) -> Transform {
    let m_skp = Mat4::from_cols_array(m_cols);
    let b = Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -1.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );
    let m_bevy = b * m_skp * b.transpose();
    let (scale, rotation, translation) = m_bevy.to_scale_rotation_translation();
    if !scale.is_finite() || !rotation.is_finite() || !translation.is_finite() {
        return Transform::IDENTITY;
    }
    Transform {
        translation,
        rotation,
        scale,
    }
}

pub(crate) fn orbit_from_skp_camera(
    eye_m: [f32; 3],
    target_m: [f32; 3],
) -> (Vec3, f32, f32, f32) {
    let eye = skp_meters_to_bevy(eye_m);
    let target = skp_meters_to_bevy(target_m);
    let offset = eye - target;
    let raw_len = offset.length();
    if raw_len < 1e-4 {
        return (target, 0.0, 0.3, 5.0);
    }
    let dir = offset / raw_len;
    let pitch = dir.y.clamp(-1.0, 1.0).asin().clamp(-1.45, 1.45);
    let yaw = dir.x.atan2(dir.z);
    let distance = raw_len.clamp(0.1, 1000.0);
    (target, yaw, pitch, distance)
}

fn file_version_stamp(path: &str) -> Option<u64> {
    let resolved = resolve_live_sync_path(path);
    let meta = std::fs::metadata(&resolved).ok()?;
    if !meta.is_file() {
        return None;
    }
    let len = meta.len();
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    Some(len ^ (mtime_ms.wrapping_mul(1_000_003)))
}

fn load_or_enqueue_base_texture(
    state: &mut LiveSyncState,
    mat_idx: usize,
    path: &str,
    max_side: u32,
    colorize: Option<([f32; 3], ColorizeMode)>,
    images: &mut Assets<Image>,
) -> Option<(Handle<Image>, bool)> {
    if path.is_empty() {
        return None;
    }
    let resolved = resolve_live_sync_path(path);
    let resolved_str = resolved.to_string_lossy().into_owned();
    let meta = std::fs::metadata(&resolved).ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let stamp = file_version_stamp(&resolved_str)?;
    let color_key = colorize.map(|(rgb, mode)| {
        let mode_id = match mode {
            ColorizeMode::Multiply => 0u8,
            ColorizeMode::Shift => 1u8,
            ColorizeMode::Tint => 2u8,
        };
        ([rgb[0].to_bits(), rgb[1].to_bits(), rgb[2].to_bits()], mode_id)
    });
    let key: TexCacheKey = (resolved_str.clone(), "base", color_key);
    state.tex_use_seq = state.tex_use_seq.wrapping_add(1);
    let seq = state.tex_use_seq;
    if let Some((cached_stamp, handle, has_alpha, _, last_used)) = state.tex_cache.get_mut(&key) {
        if *cached_stamp == stamp && images.get(&*handle).is_some() {
            *last_used = seq;
            return Some((handle.clone(), *has_alpha));
        }
    }
    if state.async_tex_enabled {
        let already_pending = state.pending_tex_keys.contains_key(&key);
        state
            .pending_tex_keys
            .entry(key.clone())
            .or_default()
            .push(PendingTexAttach {
                mat_idx,
                slot: SyncTexSlot::Base,
            });
        if !already_pending {
            if let Some(mtx) = &state.tex_job_tx {
                if let Ok(tx) = mtx.lock() {
                    let _ = tx.send(SyncTexJob {
                        key,
                        path: resolved_str,
                        metallic_path: None,
                        roughness_path: None,
                        metallic: 0.0,
                        roughness: 1.0,
                        flip_green: false,
                        max_side,
                        colorize,
                        slot: SyncTexSlot::Base,
                        stamp,
                    });
                }
            }
        }
        return None;
    }
    let bytes = std::fs::read(&resolved).ok()?;
    let (img, has_alpha) =
        decode_texture_with_colorize_capped(&bytes, repeat_sampler(), max_side, colorize)?;
    let byte_len = img.data.as_ref().map(|d| d.len() as u64).unwrap_or(0);
    let handle = images.add(img);
    state
        .tex_cache
        .insert(key, (stamp, handle.clone(), has_alpha, byte_len, seq));
    Some((handle, has_alpha))
}

fn load_or_enqueue_data_texture(
    state: &mut LiveSyncState,
    mat_idx: usize,
    path: &str,
    kind: &'static str,
    slot: SyncTexSlot,
    flip_green: bool,
    max_side: u32,
    images: &mut Assets<Image>,
) -> Option<Handle<Image>> {
    if path.is_empty() {
        return None;
    }
    let resolved = resolve_live_sync_path(path);
    let resolved_str = resolved.to_string_lossy().into_owned();
    let meta = std::fs::metadata(&resolved).ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let stamp = file_version_stamp(&resolved_str)?;
    let key: TexCacheKey = (resolved_str.clone(), kind, None);
    state.tex_use_seq = state.tex_use_seq.wrapping_add(1);
    let seq = state.tex_use_seq;
    if let Some((cached_stamp, handle, _, _, last_used)) = state.tex_cache.get_mut(&key) {
        if *cached_stamp == stamp && images.get(&*handle).is_some() {
            *last_used = seq;
            return Some(handle.clone());
        }
    }
    if state.async_tex_enabled {
        let already_pending = state.pending_tex_keys.contains_key(&key);
        state
            .pending_tex_keys
            .entry(key.clone())
            .or_default()
            .push(PendingTexAttach { mat_idx, slot });
        if !already_pending {
            if let Some(mtx) = &state.tex_job_tx {
                if let Ok(tx) = mtx.lock() {
                    let _ = tx.send(SyncTexJob {
                        key,
                        path: resolved_str,
                        metallic_path: None,
                        roughness_path: None,
                        metallic: 0.0,
                        roughness: 1.0,
                        flip_green,
                        max_side,
                        colorize: None,
                        slot,
                        stamp,
                    });
                }
            }
        }
        return None;
    }
    let bytes = std::fs::read(&resolved).ok()?;
    let img = decode_data_texture_capped(&bytes, flip_green, repeat_sampler(), max_side)?;
    let byte_len = img.data.as_ref().map(|d| d.len() as u64).unwrap_or(0);
    let handle = images.add(img);
    state
        .tex_cache
        .insert(key, (stamp, handle.clone(), false, byte_len, seq));
    Some(handle)
}

fn poll_tex_worker_results(
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
) {
    let mut results = Vec::new();
    if let Some(mtx) = &state.tex_res_rx {
        if let Ok(rx) = mtx.try_lock() {
            for _ in 0..64 {
                match rx.try_recv() {
                    Ok(r) => results.push(r),
                    Err(_) => break,
                }
            }
        }
    }
    if results.is_empty() {
        return;
    }
    state.tex_use_seq = state.tex_use_seq.wrapping_add(1);
    let seq = state.tex_use_seq;
    for res in results {
        let waiters = state.pending_tex_keys.remove(&res.key).unwrap_or_default();
        if res.slot == SyncTexSlot::MetalRough {
            let m_src_h = res.metal_src_img.map(|img| assets.images.add(img));
            let r_src_h = res.rough_src_img.map(|img| assets.images.add(img));
            let combined_h = res.img.map(|img| assets.images.add(img));
            if let Some(ref ch) = combined_h {
                state
                    .mr_src_cache
                    .insert(res.key.clone(), (res.stamp, m_src_h.clone(), r_src_h.clone()));
                state
                    .tex_cache
                    .insert(res.key, (res.stamp, ch.clone(), false, res.byte_len, seq));
            }
            for w in waiters {
                if let Some(entry) = assets.model_mats.0.get_mut(w.mat_idx) {
                    if !entry.user_edited || entry.metal_src_tex.is_none() {
                        if let Some(ref mh) = m_src_h {
                            entry.metal_src_tex = Some(mh.clone());
                        }
                    }
                    if !entry.user_edited || entry.rough_src_tex.is_none() {
                        if let Some(ref rh) = r_src_h {
                            entry.rough_src_tex = Some(rh.clone());
                        }
                    }
                    if !entry.user_edited || entry.metal_rough_tex.is_none() {
                        if let Some(ref ch) = combined_h {
                            entry.metal_rough_tex = Some(ch.clone());
                            entry.metal_rough_dirty = false;
                        }
                    }
                    apply_material(entry, &mut assets.std_mats);
                }
            }
            state.model_dirty = true;
            continue;
        }
        let Some(img) = res.img else {
            continue;
        };
        let handle = assets.images.add(img);
        state
            .tex_cache
            .insert(res.key, (res.stamp, handle.clone(), res.has_alpha, res.byte_len, seq));
        for w in waiters {
            if let Some(entry) = assets.model_mats.0.get_mut(w.mat_idx) {
                match w.slot {
                    SyncTexSlot::Base => {
                        if !entry.user_edited || entry.base_tex.is_none() {
                            entry.base_tex = Some(handle.clone());
                            entry.base_has_alpha = res.has_alpha;
                            entry.albedo = [1.0, 1.0, 1.0];
                        }
                        if !entry.user_edited
                            && !entry.emissive
                            && !entry.unlit
                            && entry.normal_src_tex.is_none()
                            && entry.rough_src_tex.is_none()
                            && !state.pending_auto_pbr_mats.contains(&w.mat_idx)
                        {
                            state.pending_auto_pbr_mats.push(w.mat_idx);
                        }
                    }
                    SyncTexSlot::Normal => {
                        if entry.normal_src_tex.is_none() {
                            entry.normal_src_tex = Some(handle.clone());
                            entry.normal_tex = Some(handle.clone());
                            entry.normal_applied = 1.0;
                        }
                    }
                    SyncTexSlot::Occlusion => {
                        if entry.occlusion_src_tex.is_none() {
                            entry.occlusion_src_tex = Some(handle.clone());
                            entry.occlusion_tex = Some(handle.clone());
                            entry.ao_applied = 1.0;
                        }
                    }
                    SyncTexSlot::MetalRough => {}
                }
                apply_material(entry, &mut assets.std_mats);
            }
        }
        state.model_dirty = true;
    }
}

fn prune_tex_cache(state: &mut LiveSyncState, model_mats: &ModelMaterials, gpu_vram_mb: u64) {
    let vram_budget = if gpu_vram_mb > 0 {
        (gpu_vram_mb.saturating_mul(1024 * 1024) * 45) / 100
    } else {
        MAX_TEX_CACHE_BYTES
    };
    let cap_bytes = MAX_TEX_CACHE_BYTES.min(vram_budget.max(64 * 1024 * 1024));
    let total_bytes: u64 = state.tex_cache.values().map(|(_, _, _, b, _)| *b).sum();
    if total_bytes <= cap_bytes {
        return;
    }

    let mut active_ids = HashSet::new();
    for entry in &model_mats.0 {
        for h in [
            &entry.base_tex,
            &entry.normal_tex,
            &entry.normal_src_tex,
            &entry.occlusion_tex,
            &entry.occlusion_src_tex,
            &entry.metal_rough_tex,
            &entry.depth_tex,
        ]
        .into_iter()
        .flatten()
        {
            active_ids.insert(h.id());
        }
    }

    let mut evictable: Vec<(TexCacheKey, u64, u64)> = state
        .tex_cache
        .iter()
        .filter_map(|(k, (_, h, _, b, seq))| {
            if active_ids.contains(&h.id()) {
                None
            } else {
                Some((k.clone(), *b, *seq))
            }
        })
        .collect();
    evictable.sort_by_key(|(_, _, seq)| *seq);

    let mut remaining = total_bytes;
    for (k, b, _) in evictable {
        if remaining <= cap_bytes {
            break;
        }
        state.tex_cache.remove(&k);
        state.mr_src_cache.remove(&k);
        remaining = remaining.saturating_sub(b);
    }
}

fn prune_def_cache(state: &mut LiveSyncState) {
    if state.def_cache_bytes <= MAX_DEF_CACHE_BYTES {
        return;
    }
    let mut keys: Vec<(String, u64, usize)> = state
        .def_mesh_cache
        .iter()
        .map(|(k, d)| (k.clone(), d.last_used, d.total_bytes))
        .collect();
    keys.sort_by_key(|(_, seq, _)| *seq);
    for (k, _, bytes) in keys {
        if state.def_cache_bytes <= MAX_DEF_CACHE_BYTES {
            break;
        }
        state.def_mesh_cache.remove(&k);
        state.def_cache_bytes = state.def_cache_bytes.saturating_sub(bytes);
    }
}

fn load_rgba_cached(
    state: &mut LiveSyncState,
    path: &str,
    max_side: u32,
) -> Option<image::RgbaImage> {
    if path.is_empty() {
        return None;
    }
    let resolved = resolve_live_sync_path(path);
    let resolved_str = resolved.to_string_lossy().into_owned();
    let stamp = file_version_stamp(&resolved_str)?;
    let key = (resolved_str, max_side);
    if let Some((cached_stamp, cached_img)) = state.rgba_cache.get(&key) {
        if *cached_stamp == stamp {
            return cached_img.clone();
        }
    }
    let bytes = std::fs::read(&resolved).ok()?;
    let decoded = decode_data_rgba(&bytes, false).map(|r| maybe_downscale(r, max_side));
    state.rgba_cache.insert(key, (stamp, decoded.clone()));
    decoded
}

fn heuristic_metal_roughness(name: &str, albedo: [f32; 3], opacity: f32) -> (f32, f32) {
    let n = name.to_lowercase();
    let corrugated = n.contains("corrogat")
        || n.contains("corrugat")
        || n.contains("gelombang")
        || n.contains("ondul");
    let metal = corrugated
        || [
            "metal",
            "stainless",
            "steel",
            "aluminium",
            "aluminum",
            "chrome",
            "brass",
            "copper",
            "besi",
            "baja",
            "galvan",
            "zinc",
            "titanium",
            "acier",
            "inox",
            "laiton",
            "cuivre",
            "titane",
            "métal",
        ]
        .iter()
        .any(|k| n.contains(k));
    let lum = 0.2126 * albedo[0] + 0.7152 * albedo[1] + 0.0722 * albedo[2];
    if metal && lum >= 0.2 {
        (1.0, if corrugated { 0.55 } else { 0.35 })
    } else if opacity < arunika_core::OPAQUE_THRESHOLD {
        (0.0, 0.15)
    } else {
        (0.0, 0.9)
    }
}

fn heuristic_emissive(name: &str) -> bool {
    arunika_core::is_emissive_material_name(name)
}

fn entry_display_name(name: &str, cull: CullMode) -> String {
    match cull {
        CullMode::Both => name.to_string(),
        CullMode::Front => format!("{name} (front)"),
        CullMode::Back => format!("{name} (back)"),
    }
}

fn populate_entry_from_payload(
    state: &mut LiveSyncState,
    mat_idx: usize,
    entry: &mut MatEntry,
    payload: &LiveMaterialPayload,
    cull: CullMode,
    max_side: u32,
    images: &mut Assets<Image>,
) {
    let eff_a = (payload.rgba[3] * payload.alpha).clamp(0.0, 1.0);
    let raw_rgb = [
        payload.rgba[0].clamp(0.0, 1.0),
        payload.rgba[1].clamp(0.0, 1.0),
        payload.rgba[2].clamp(0.0, 1.0),
    ];

    let colorize_param = if payload.colorized && !payload.texture_precolorized {
        let mode = if payload.colorize_type == 1 {
            ColorizeMode::Tint
        } else {
            ColorizeMode::Shift
        };
        Some((raw_rgb, mode))
    } else {
        None
    };

    let (base_tex, base_has_alpha) = match payload.texture_path.as_deref() {
        Some(tp) if !tp.is_empty() => {
            match load_or_enqueue_base_texture(
                state,
                mat_idx,
                tp,
                max_side,
                colorize_param,
                images,
            ) {
                Some((h, alpha)) => (Some(h), alpha),
                None => (None, false),
            }
        }
        _ => (None, false),
    };

    // Match skp.rs + build_model: textured materials keep WHITE albedo (any SketchUp
    // RGB/HSB/HLS adjustment is baked into the base texture either by SketchUp or here).
    let albedo = if base_tex.is_some() {
        [1.0, 1.0, 1.0]
    } else {
        raw_rgb
    };

    let (metallic, roughness) = if payload.pbr {
        (
            payload.metallic.clamp(0.0, 1.0),
            payload.roughness.clamp(0.02, 1.0),
        )
    } else {
        heuristic_metal_roughness(&payload.name, raw_rgb, eff_a)
    };

    let normal_tex = payload.normal_texture_path.as_deref().and_then(|p| {
        load_or_enqueue_data_texture(
            state,
            mat_idx,
            p,
            if payload.normal_flip_green {
                "normal_dx"
            } else {
                "normal_gl"
            },
            SyncTexSlot::Normal,
            payload.normal_flip_green,
            max_side,
            images,
        )
    });
    let occlusion_tex = payload.ao_texture_path.as_deref().and_then(|p| {
        load_or_enqueue_data_texture(
            state,
            mat_idx,
            p,
            "ao",
            SyncTexSlot::Occlusion,
            false,
            max_side,
            images,
        )
    });

    let (metal_src_tex, rough_src_tex, metal_rough_tex) =
        if payload.metallic_texture_path.is_none() && payload.roughness_texture_path.is_none() {
            (None, None, None)
        } else if state.async_tex_enabled {
            let m_path = payload
                .metallic_texture_path
                .as_deref()
                .filter(|p| !p.is_empty())
                .map(|p| resolve_live_sync_path(p).to_string_lossy().into_owned());
            let r_path = payload
                .roughness_texture_path
                .as_deref()
                .filter(|p| !p.is_empty())
                .map(|p| resolve_live_sync_path(p).to_string_lossy().into_owned());
            let m_stamp = m_path.as_deref().and_then(file_version_stamp).unwrap_or(0);
            let r_stamp = r_path.as_deref().and_then(file_version_stamp).unwrap_or(0);
            let stamp = m_stamp ^ r_stamp.wrapping_mul(1_000_003);
            let composite = format!(
                "{}|{}|{:.3}|{:.3}",
                m_path.as_deref().unwrap_or(""),
                r_path.as_deref().unwrap_or(""),
                metallic,
                roughness
            );
            let mr_key: TexCacheKey = (composite, "metal_rough", None);
            state.tex_use_seq = state.tex_use_seq.wrapping_add(1);
            let seq = state.tex_use_seq;
            if let Some((cs, ch, _, _, last_used)) = state.tex_cache.get_mut(&mr_key) {
                if *cs == stamp && images.get(&*ch).is_some() {
                    *last_used = seq;
                    let (m_src, r_src) = state
                        .mr_src_cache
                        .get(&mr_key)
                        .and_then(|(ms, mh, rh)| {
                            if *ms == stamp {
                                Some((mh.clone(), rh.clone()))
                            } else {
                                None
                            }
                        })
                        .unwrap_or((None, None));
                    (m_src, r_src, Some(ch.clone()))
                } else {
                    let already = state.pending_tex_keys.contains_key(&mr_key);
                    state
                        .pending_tex_keys
                        .entry(mr_key.clone())
                        .or_default()
                        .push(PendingTexAttach {
                            mat_idx,
                            slot: SyncTexSlot::MetalRough,
                        });
                    if !already {
                        if let Some(mtx) = &state.tex_job_tx {
                            if let Ok(tx) = mtx.lock() {
                                let _ = tx.send(SyncTexJob {
                                    key: mr_key,
                                    path: String::new(),
                                    metallic_path: m_path,
                                    roughness_path: r_path,
                                    metallic,
                                    roughness,
                                    flip_green: false,
                                    max_side,
                                    colorize: None,
                                    slot: SyncTexSlot::MetalRough,
                                    stamp,
                                });
                            }
                        }
                    }
                    (None, None, None)
                }
            } else {
                let already = state.pending_tex_keys.contains_key(&mr_key);
                state
                    .pending_tex_keys
                    .entry(mr_key.clone())
                    .or_default()
                    .push(PendingTexAttach {
                        mat_idx,
                        slot: SyncTexSlot::MetalRough,
                    });
                if !already {
                    if let Some(mtx) = &state.tex_job_tx {
                        if let Ok(tx) = mtx.lock() {
                            let _ = tx.send(SyncTexJob {
                                key: mr_key,
                                path: String::new(),
                                metallic_path: m_path,
                                roughness_path: r_path,
                                metallic,
                                roughness,
                                flip_green: false,
                                max_side,
                                colorize: None,
                                slot: SyncTexSlot::MetalRough,
                                stamp,
                            });
                        }
                    }
                }
                (None, None, None)
            }
        } else {
            let metal_rgba = payload
                .metallic_texture_path
                .as_deref()
                .and_then(|p| load_rgba_cached(state, p, max_side));
            let rough_rgba = payload
                .roughness_texture_path
                .as_deref()
                .and_then(|p| load_rgba_cached(state, p, max_side));

            let sampler = repeat_sampler();
            let metal_src_tex = metal_rgba
                .as_ref()
                .map(|r| images.add(image_cpu_only(r.clone(), TextureFormat::Rgba8Unorm)));
            let rough_src_tex = rough_rgba
                .as_ref()
                .map(|r| images.add(image_cpu_only(r.clone(), TextureFormat::Rgba8Unorm)));
            let metal_rough_tex = combine_metal_roughness_rgba(
                metal_rgba.as_ref(),
                rough_rgba.as_ref(),
                metallic,
                roughness,
                false,
                false,
                1.0,
                1.0,
                sampler,
            )
            .map(|img| images.add(img));
            (metal_src_tex, rough_src_tex, metal_rough_tex)
        };

    entry.albedo = albedo;
    entry.opacity = eff_a;
    entry.roughness = roughness;
    entry.metallic = metallic;
    entry.cull = cull;
    entry.base_tex = base_tex;
    entry.base_has_alpha = base_has_alpha;
    entry.normal_tex = normal_tex.clone();
    entry.normal_src_tex = normal_tex;
    entry.normal = payload.normal_scale.clamp(0.0, 1.0);
    entry.normal_applied = 1.0;
    entry.occlusion_tex = occlusion_tex.clone();
    entry.occlusion_src_tex = occlusion_tex;
    entry.ao = payload.ao_strength.clamp(0.0, 1.0);
    entry.ao_applied = 1.0;
    entry.metal_src_tex = metal_src_tex;
    entry.rough_src_tex = rough_src_tex;
    entry.metal_rough_tex = metal_rough_tex;
    entry.metal_rough_dirty = false;
    let has_native_pbr = payload.pbr
        || payload.normal_texture_path.is_some()
        || payload.roughness_texture_path.is_some()
        || payload.ao_texture_path.is_some();
    if !entry.user_edited
        && !has_native_pbr
        && !entry.emissive
        && !entry.unlit
        && entry.base_tex.is_some()
        && entry.normal_src_tex.is_none()
        && entry.rough_src_tex.is_none()
        && !state.pending_auto_pbr_mats.contains(&mat_idx)
    {
        state.pending_auto_pbr_mats.push(mat_idx);
    }
    if heuristic_emissive(&payload.name) && !entry.emissive {
        entry.emissive = true;
        entry.emissive_intensity = 4.0;
        entry.emissive_light_only = true;
        entry.emissive_color = raw_rgb;
    }
    if !entry.user_edited && !entry.emissive {
        crate::apply_arch_material_heuristics(&payload.name, entry, has_native_pbr);
    }
}

fn upsert_live_material(
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    payload: &LiveMaterialPayload,
    cull: CullMode,
    max_side: u32,
    is_delta: bool,
) -> (usize, Handle<StandardMaterial>) {
    let key = (payload.name.clone(), cull_key_suffix(cull));
    if !is_delta {
        state
            .mat_defs
            .insert(payload.name.clone(), payload.clone());
    } else if cull == CullMode::Both {
        state
            .mat_defs
            .insert(payload.name.clone(), payload.clone());
    }

    if let Some(&idx) = state.mat_index_by_key.get(&key) {
        if let Some(entry) = assets.model_mats.0.get_mut(idx) {
            if is_delta && entry.user_edited {
                apply_material(entry, &mut assets.std_mats);
                return (idx, entry.handle.clone());
            }
            let saved = if entry.user_edited {
                Some(MaterialOverrideSnap::from_entry(entry))
            } else {
                None
            };
            populate_entry_from_payload(
                state,
                idx,
                entry,
                payload,
                cull,
                max_side,
                &mut assets.images,
            );
            if let Some(snap) = saved {
                snap.apply_to_entry(entry);
            }
            apply_material(entry, &mut assets.std_mats);
            return (idx, entry.handle.clone());
        }
    }

    let handle = assets.std_mats.add(StandardMaterial::default());
    let mut entry = MatEntry {
        name: entry_display_name(&payload.name, cull),
        handle: handle.clone(),
        specular: 0.5,
        ior: 1.5,
        attenuation_color: [1.0, 1.0, 1.0],
        attenuation_distance: 20.0,
        specular_tint: [1.0, 1.0, 1.0],
        normal_on: true,
        rough_on: true,
        metal_on: true,
        ao_on: true,
        depth_on: true,
        normal: 1.0,
        ao: 1.0,
        normal_applied: 1.0,
        ao_applied: 1.0,
        rough_strength: 1.0,
        metal_strength: 1.0,
        cast_shadow: true,
        uv_stretch: [1.0, 1.0],
        tex_scale: 1.0,
        emissive_intensity: 1.0,
        emissive_fixture_visible: true,
        emissive_color: [1.0, 1.0, 1.0],
        template: "Custom".to_string(),
        ..Default::default()
    };
    let idx = assets.model_mats.0.len();
    populate_entry_from_payload(
        state,
        idx,
        &mut entry,
        payload,
        cull,
        max_side,
        &mut assets.images,
    );
    if let Some(snap) = state.preserved_overrides.remove(&key) {
        snap.apply_to_entry(&mut entry);
    }
    apply_material(&entry, &mut assets.std_mats);

    assets.model_mats.0.push(entry);
    state.mat_index_by_key.insert(key, idx);
    (idx, handle)
}

fn ensure_material_for_patch(
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    name: &str,
    cull: CullMode,
    max_side: u32,
) -> (usize, Handle<StandardMaterial>) {
    let key = (name.to_string(), cull_key_suffix(cull));
    if let Some(&idx) = state.mat_index_by_key.get(&key) {
        if let Some(entry) = assets.model_mats.0.get(idx) {
            return (idx, entry.handle.clone());
        }
    }
    if let Some(base_payload) = state.mat_defs.get(name).cloned() {
        return upsert_live_material(state, assets, &base_payload, cull, max_side, false);
    }
    let fallback = LiveMaterialPayload {
        name: name.to_string(),
        rgba: [0.82, 0.82, 0.82, 1.0],
        alpha: 1.0,
        colorized: false,
        colorize_type: 0,
        texture_precolorized: false,
        pbr: false,
        roughness: 0.9,
        metallic: 0.0,
        texture_path: None,
        metallic_texture_path: None,
        roughness_texture_path: None,
        normal_texture_path: None,
        normal_scale: 1.0,
        normal_flip_green: true,
        ao_texture_path: None,
        ao_strength: 1.0,
        cull: cull_key_suffix(cull).to_string(),
    };
    upsert_live_material(state, assets, &fallback, cull, max_side, false)
}

/// Computes analytic per-vertex MikkTSpace-compatible tangents (`[x, y, z, sign]`)
/// for a non-indexed `TriangleList` in O(V) time instead of quadratic mikktspace welding.
pub(crate) fn compute_triangle_list_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
) -> Vec<[f32; 4]> {
    let vert_count = positions.len().min(normals.len()).min(uvs.len());
    let mut tangents = Vec::with_capacity(positions.len());
    let tri_count = vert_count / 3;

    for tri in 0..tri_count {
        let i0 = tri * 3;
        let i1 = i0 + 1;
        let i2 = i0 + 2;

        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let uv0 = uvs[i0];
        let uv1 = uvs[i1];
        let uv2 = uvs[i2];

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;

        let (t_face, b_face) = if det.abs() > 1.0e-8 {
            let inv_det = 1.0 / det;
            ((e1 * dv2 - e2 * dv1) * inv_det, (e2 * du1 - e1 * du2) * inv_det)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        };

        for idx in [i0, i1, i2] {
            let mut n = Vec3::from_array(normals[idx]).normalize_or_zero();
            if n.length_squared() <= 1.0e-6 {
                n = Vec3::Y;
            }
            let ortho = t_face - n * n.dot(t_face);
            let t = ortho.normalize_or_zero();
            let (tangent, handedness) = if t.length_squared() > 1.0e-6 {
                let w = if n.cross(t).dot(b_face) < 0.0 {
                    1.0
                } else {
                    -1.0
                };
                (t, w)
            } else {
                let ref_axis = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
                let fallback = ref_axis.cross(n).normalize_or_zero();
                let fallback = if fallback.length_squared() > 1.0e-6 {
                    fallback
                } else {
                    Vec3::X
                };
                (fallback, 1.0)
            };
            tangents.push([tangent.x, tangent.y, tangent.z, handedness]);
        }
    }

    while tangents.len() < positions.len() {
        tangents.push([1.0, 0.0, 0.0, 1.0]);
    }
    tangents
}

/// Computes analytic per-vertex tangents (`[x, y, z, sign]`) for an indexed
/// `TriangleList` in O(V + T) time without invoking quadratic MikkTSpace welding.
pub(crate) fn compute_indexed_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let vert_count = positions.len().min(normals.len()).min(uvs.len());
    let mut tan1 = vec![Vec3::ZERO; vert_count];
    let mut tan2 = vec![Vec3::ZERO; vert_count];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= vert_count || i1 >= vert_count || i2 >= vert_count {
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let uv0 = uvs[i0];
        let uv1 = uvs[i1];
        let uv2 = uvs[i2];

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1.0e-8 {
            continue;
        }
        let inv_det = 1.0 / det;
        let tri_weight = e1.cross(e2).length().max(1.0e-6);
        let t_face = ((e1 * dv2 - e2 * dv1) * inv_det).normalize_or_zero() * tri_weight;
        let b_face = ((e2 * du1 - e1 * du2) * inv_det).normalize_or_zero() * tri_weight;
        for &idx in &[i0, i1, i2] {
            tan1[idx] += t_face;
            tan2[idx] += b_face;
        }
    }

    let mut tangents = Vec::with_capacity(positions.len());
    for vi in 0..vert_count {
        let mut n = Vec3::from_array(normals[vi]).normalize_or_zero();
        if n.length_squared() <= 1.0e-6 {
            n = Vec3::Y;
        }
        let t_acc = tan1[vi];
        let t = (t_acc - n * n.dot(t_acc)).normalize_or_zero();
        let (tangent, handedness) = if t.length_squared() > 1.0e-6 {
            let w = if n.cross(t).dot(tan2[vi]) < 0.0 {
                1.0
            } else {
                -1.0
            };
            (t, w)
        } else {
            let ref_axis = if n.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
            let fallback = ref_axis.cross(n).normalize_or_zero();
            let fallback = if fallback.length_squared() > 1.0e-6 {
                fallback
            } else {
                Vec3::X
            };
            (fallback, 1.0)
        };
        tangents.push([tangent.x, tangent.y, tangent.z, handedness]);
    }
    while tangents.len() < positions.len() {
        tangents.push([1.0, 0.0, 0.0, 1.0]);
    }
    tangents
}

pub(crate) fn prepare_skp_mesh(
    positions_skp: &[f32],
    normals_skp: &[f32],
    uvs: &[f32],
) -> Option<PreparedSkpMesh> {
    let vert_count = (positions_skp.len() / 3 / 3) * 3;
    if vert_count < 3 {
        return None;
    }
    let mut pos_bevy = Vec::with_capacity(vert_count);
    let mut norm_bevy = Vec::with_capacity(vert_count);
    let mut uv_bevy = Vec::with_capacity(vert_count);
    let mut min_v = Vec3::splat(f32::INFINITY);
    let mut max_v = Vec3::splat(f32::NEG_INFINITY);
    let mut any_finite = false;

    for i in 0..vert_count {
        let px = positions_skp[i * 3];
        let py = positions_skp[i * 3 + 1];
        let pz = positions_skp[i * 3 + 2];
        let bevy_p = [px, pz, -py];
        pos_bevy.push(bevy_p);
        let p_vec = Vec3::from_array(bevy_p);
        if p_vec.is_finite() {
            min_v = min_v.min(p_vec);
            max_v = max_v.max(p_vec);
            any_finite = true;
        }

        if i * 3 + 2 < normals_skp.len() {
            let nx = normals_skp[i * 3];
            let ny = normals_skp[i * 3 + 1];
            let nz = normals_skp[i * 3 + 2];
            let v = Vec3::new(nx, nz, -ny).normalize_or_zero();
            let n = if v.length_squared() > 1e-4 { v } else { Vec3::Y };
            norm_bevy.push([n.x, n.y, n.z]);
        } else {
            norm_bevy.push([0.0, 1.0, 0.0]);
        }

        if i * 2 + 1 < uvs.len() {
            // Wire protocol (`geometry.rb`) already flips V (`1.0 - v`) to Bevy top-left origin.
            uv_bevy.push([uvs[i * 2], uvs[i * 2 + 1]]);
        } else {
            uv_bevy.push([0.0, 0.0]);
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    let tangents = compute_triangle_list_tangents(&pos_bevy, &norm_bevy, &uv_bevy);
    mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos_bevy);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, norm_bevy);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv_bevy.clone());

    Some(PreparedSkpMesh {
        mesh,
        tri_count: vert_count / 3,
        local_bounds: any_finite.then_some((min_v, max_v)),
        uv_base: uv_bevy,
        cpu_bytes: vert_count * 32,
    })
}

fn prepare_live_sync_msg(msg: LiveSyncMsg) -> LiveSyncMsg {
    match msg {
        LiveSyncMsg::MeshPatch {
            node_key,
            name,
            replace_node,
            material,
            layer,
            cull,
            positions,
            normals,
            uvs,
        } => LiveSyncMsg::PreparedMeshPatch {
            node_key,
            name,
            replace_node,
            material,
            layer,
            cull,
            prepared: prepare_skp_mesh(&positions, &normals, &uvs),
        },
        LiveSyncMsg::DefMeshPatch {
            def_key,
            rev,
            material,
            layer,
            cull,
            positions,
            normals,
            uvs,
        } => LiveSyncMsg::PreparedDefMeshPatch {
            def_key,
            rev,
            material,
            layer,
            cull,
            prepared: prepare_skp_mesh(&positions, &normals, &uvs),
        },
        other => other,
    }
}

pub(crate) fn build_bevy_mesh_from_skp_arrays(
    positions_skp: &[f32],
    normals_skp: &[f32],
    uvs: &[f32],
) -> Option<Mesh> {
    prepare_skp_mesh(positions_skp, normals_skp, uvs).map(|p| p.mesh)
}

fn merge_bounds(a: Option<(Vec3, Vec3)>, b: Option<(Vec3, Vec3)>) -> Option<(Vec3, Vec3)> {
    match (a, b) {
        (Some((la, ha)), Some((lb, hb))) => Some((la.min(lb), ha.max(hb))),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn transform_aabb(lo: Vec3, hi: Vec3, t: &Transform) -> (Vec3, Vec3) {
    let m = t.to_matrix();
    let mut wlo = Vec3::splat(f32::INFINITY);
    let mut whi = Vec3::splat(f32::NEG_INFINITY);
    for ix in [lo.x, hi.x] {
        for iy in [lo.y, hi.y] {
            for iz in [lo.z, hi.z] {
                let p = m.transform_point3(Vec3::new(ix, iy, iz));
                wlo = wlo.min(p);
                whi = whi.max(p);
            }
        }
    }
    (wlo, whi)
}

fn cleanup_node_parts(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    cleanup: &LiveSyncSceneCleanup,
    node_key: &str,
) {
    let Some(rec) = state.node_roots.get_mut(node_key) else {
        return;
    };
    let mut removed_by_mat: HashMap<usize, HashSet<Entity>> = HashMap::new();
    for (mat_idx, ent, mesh_h, _, shared_mesh, _) in rec.parts.drain(..) {
        commands.entity(ent).despawn();
        if !shared_mesh {
            assets.meshes.remove(&mesh_h);
        }
        removed_by_mat.entry(mat_idx).or_default().insert(ent);
    }
    for (mat_idx, ents) in &removed_by_mat {
        if let Some(entry) = assets.model_mats.0.get_mut(*mat_idx) {
            entry.parts.retain(|p| !ents.contains(&p.entity));
        }
    }
    rec.tri_count = 0;
    rec.local_bounds = None;
    for (light_ent, marker) in cleanup.emissive_q.iter() {
        if removed_by_mat.contains_key(&marker.material) {
            commands.entity(light_ent).despawn();
        }
    }
}

fn remove_node_entirely(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    cleanup: &LiveSyncSceneCleanup,
    node_key: &str,
) {
    cleanup_node_parts(commands, state, assets, cleanup, node_key);
    if let Some(rec) = state.node_roots.remove(node_key) {
        commands.entity(rec.root_entity).despawn();
        state.model_dirty = true;
    }
}

fn remove_nodes_by_prefix(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    cleanup: &LiveSyncSceneCleanup,
    prefix: &str,
) {
    let slash_prefix = format!("{prefix}/");
    let matching_keys: Vec<String> = state
        .node_roots
        .keys()
        .filter(|k| *k == prefix || k.starts_with(&slash_prefix))
        .cloned()
        .collect();
    for key in matching_keys {
        remove_node_entirely(commands, state, assets, cleanup, &key);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_prepared_mesh_patch(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    cleanup: &LiveSyncSceneCleanup,
    live_hidden_q: &mut Query<&mut LiveHidden>,
    max_side: u32,
    node_key: String,
    name: String,
    replace_node: bool,
    material: String,
    layer: String,
    cull: String,
    prepared: Option<PreparedSkpMesh>,
) {
    state.last_seen = Some(Instant::now());
    if state.paused {
        return;
    }
    let was_empty = state.node_roots.is_empty();
    if replace_node {
        cleanup_node_parts(commands, state, assets, cleanup, &node_key);
    }
    let root_ent = ensure_node_root(commands, state, &node_key, &name, false, Transform::IDENTITY);
    if let Some(prep) = prepared {
        if replace_node {
            if let Some(rec) = state.node_roots.get_mut(&node_key) {
                rec.hidden = false;
            }
            set_root_live_hidden(commands, live_hidden_q, root_ent, false);
        }
        let cull_mode = parse_cull(&cull);
        let (mat_idx, mat_h) =
            ensure_material_for_patch(state, assets, &material, cull_mode, max_side);
        let mesh_h = assets.meshes.add(prep.mesh);
        let ent = commands
            .spawn((
                Mesh3d(mesh_h.clone()),
                MeshMaterial3d(mat_h),
                Transform::IDENTITY,
                Visibility::Visible,
                ModelMesh,
                LayerName(layer.clone()),
                LiveSyncNode {
                    node_key: node_key.clone(),
                },
                ChildOf(root_ent),
            ))
            .id();
        if let Some(entry) = assets.model_mats.0.get_mut(mat_idx) {
            entry.parts.push(MatPart {
                entity: ent,
                mesh: mesh_h.clone(),
                uv_base: Arc::new(prep.uv_base),
                orig_entry: mat_idx,
            });
        }
        if let Some(rec) = state.node_roots.get_mut(&node_key) {
            rec.parts
                .push((mat_idx, ent, mesh_h, layer, false, prep.tri_count));
            rec.tri_count += prep.tri_count;
            rec.local_bounds = merge_bounds(rec.local_bounds, prep.local_bounds);
        }
        if was_empty && !state.blocking_initial_sync {
            state.reframe_after_commit = true;
        }
        state.model_dirty = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_prepared_def_mesh_patch(
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    def_key: String,
    rev: u64,
    material: String,
    layer: String,
    cull: String,
    prepared: Option<PreparedSkpMesh>,
) {
    state.last_seen = Some(Instant::now());
    if state.paused {
        return;
    }
    if let Some(prep) = prepared {
        let uv_base: Arc<Vec<[f32; 2]>> = Arc::new(prep.uv_base);
        let mesh_h = assets.meshes.add(prep.mesh);
        state.def_use_seq = state.def_use_seq.wrapping_add(1);
        let seq = state.def_use_seq;
        let mut evicted_old = 0usize;
        {
            let entry = state.def_mesh_cache.entry(def_key).or_insert_with(|| CachedDef {
                rev,
                parts: Vec::new(),
                total_bytes: 0,
                last_used: seq,
            });
            if entry.rev != rev {
                evicted_old = entry.total_bytes;
                entry.rev = rev;
                entry.parts.clear();
                entry.total_bytes = 0;
            }
            entry.last_used = seq;
            entry.total_bytes = entry.total_bytes.saturating_add(prep.cpu_bytes);
            entry.parts.push(CachedDefPart {
                material,
                layer,
                cull: parse_cull(&cull),
                mesh: mesh_h,
                uv_base,
                uv_owner_attached: false,
                tri_count: prep.tri_count,
                local_bounds: prep.local_bounds,
                cpu_bytes: prep.cpu_bytes,
            });
        }
        state.def_cache_bytes = state
            .def_cache_bytes
            .saturating_sub(evicted_old)
            .saturating_add(prep.cpu_bytes);
        prune_def_cache(state);
    }
}

fn ensure_node_root(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    node_key: &str,
    name: &str,
    is_group: bool,
    transform: Transform,
) -> Entity {
    if let Some(rec) = state.node_roots.get_mut(node_key) {
        if !name.is_empty() {
            rec.name = name.to_string();
        }
        rec.is_group = is_group;
        rec.world_transform = transform;
        return rec.root_entity;
    }
    let node_index = state.next_node_index;
    state.next_node_index += 1;
    let display_name = if name.is_empty() {
        if node_key == "__loose_root__" {
            "Loose Geometry".to_string()
        } else {
            node_key.to_string()
        }
    } else {
        name.to_string()
    };
    let root_entity = commands
        .spawn((
            ObjectRoot {
                node: node_index,
                centroid: Vec3::ZERO,
            },
            LiveSyncNodeRoot {
                node_key: node_key.to_string(),
            },
            LiveHidden(false),
            transform,
            Visibility::default(),
        ))
        .id();
    state.node_roots.insert(
        node_key.to_string(),
        LiveNodeRecord {
            root_entity,
            name: display_name,
            is_group,
            node_index,
            parts: Vec::new(),
            tri_count: 0,
            local_bounds: None,
            world_transform: transform,
            hidden: false,
        },
    );
    root_entity
}

fn set_root_live_hidden(
    commands: &mut Commands,
    live_hidden_q: &mut Query<&mut LiveHidden>,
    root_ent: Entity,
    hidden: bool,
) {
    if let Ok(mut lh) = live_hidden_q.get_mut(root_ent) {
        if lh.0 != hidden {
            lh.0 = hidden;
        }
    } else {
        commands.entity(root_ent).insert(LiveHidden(hidden));
    }
}

fn parse_light_kind(s: &str) -> crate::lights::LightKind {
    match s.to_ascii_lowercase().as_str() {
        "spot" => crate::lights::LightKind::Spot,
        "rect" => crate::lights::LightKind::Rect,
        "strip" => crate::lights::LightKind::Strip,
        "disc" => crate::lights::LightKind::Disc,
        _ => crate::lights::LightKind::Point,
    }
}

fn live_light_payload_to_state(
    p: &LiveLightPayload,
    hidden_layers: &[String],
) -> crate::lights::LightState {
    let kind = parse_light_kind(&p.kind);
    let pos = skp_meters_to_bevy(p.position);
    let raw_dir = skp_meters_to_bevy(p.direction).normalize_or_zero();
    let dir = if raw_dir.length_squared() > 1e-6 {
        raw_dir
    } else {
        Vec3::NEG_Y
    };
    let right_axis = p
        .right_axis
        .map(skp_meters_to_bevy)
        .map(|v| v.normalize_or_zero())
        .filter(|v| v.length_squared() > 1e-6)
        .map(|v| v.to_array());
    let (inner_angle_deg, outer_angle_deg) =
        crate::lights::normalize_spot_angles(p.inner_angle_deg, p.outer_angle_deg);
    let visible_by_layer = !hidden_layers.iter().any(|l| l == &p.layer);
    crate::lights::LightState {
        name: if p.name.trim().is_empty() {
            String::new()
        } else {
            p.name.trim().to_string()
        },
        kind,
        position: pos.to_array(),
        direction: dir.to_array(),
        right_axis,
        color: [
            p.color[0].clamp(0.0, 1.0),
            p.color[1].clamp(0.0, 1.0),
            p.color[2].clamp(0.0, 1.0),
        ],
        temperature_kelvin: p.temperature_kelvin.clamp(1000.0, 12000.0),
        intensity: p.intensity.clamp(0.0, 500_000.0),
        range: p.range.clamp(0.1, 200.0),
        size: p.size.clamp(0.05, 20.0),
        inner_angle_deg,
        outer_angle_deg,
        on: p.on && visible_by_layer,
        fixture_visible: p.fixture_visible,
        cast_shadow: p.cast_shadow,
        light_only: p.light_only,
        ies_profile: None,
        live_sync_key: Some(p.light_key.clone()),
        group: None,
        definition_key: p.definition_key.clone(),
        definition_name: p.definition_name.clone(),
    }
}

fn shift_light_indices_on_remove(ui_state: &mut UiState, removed_idx: usize, replacement: Option<usize>) {
    let mut next = Vec::with_capacity(ui_state.selected_lights.len());
    for &i in &ui_state.selected_lights {
        if i == removed_idx {
            if let Some(r) = replacement {
                if !next.contains(&r) {
                    next.push(r);
                }
            }
        } else {
            let shifted = if i > removed_idx { i - 1 } else { i };
            if !next.contains(&shifted) {
                next.push(shifted);
            }
        }
    }
    ui_state.selected_lights = next;
    ui_state.selected_light = match ui_state.selected_light {
        Some(sel) if sel == removed_idx => replacement.or_else(|| ui_state.selected_lights.last().copied()),
        Some(sel) if sel > removed_idx => Some(sel - 1),
        other => other,
    };
}

fn light_prop_approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

fn light_vec3_approx(a: [f32; 3], b: [f32; 3]) -> bool {
    light_prop_approx(a[0], b[0])
        && light_prop_approx(a[1], b[1])
        && light_prop_approx(a[2], b[2])
}

fn light_opt_vec3_approx(a: Option<[f32; 3]>, b: Option<[f32; 3]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => light_vec3_approx(x, y),
        (None, None) => true,
        _ => false,
    }
}

fn merge_live_light_state(
    existing: &crate::lights::LightState,
    prev_skp: Option<&crate::lights::LightState>,
    incoming: crate::lights::LightState,
) -> crate::lights::LightState {
    let mut out = existing.clone();
    out.live_sync_key = incoming.live_sync_key.clone();
    out.definition_key = incoming.definition_key.clone();
    out.definition_name = incoming.definition_name.clone();
    out.kind = incoming.kind;
    let Some(prev) = prev_skp else {
        out.position = incoming.position;
        out.direction = incoming.direction;
        out.right_axis = incoming.right_axis;
        return out;
    };
    if !incoming.name.is_empty() && incoming.name != prev.name {
        out.name = incoming.name;
    }
    if !light_vec3_approx(incoming.position, prev.position) {
        out.position = incoming.position;
    }
    if !light_vec3_approx(incoming.direction, prev.direction) {
        out.direction = incoming.direction;
    }
    if !light_opt_vec3_approx(incoming.right_axis, prev.right_axis) {
        out.right_axis = incoming.right_axis;
    }
    if !light_vec3_approx(incoming.color, prev.color) {
        out.color = incoming.color;
    }
    if !light_prop_approx(incoming.temperature_kelvin, prev.temperature_kelvin) {
        out.temperature_kelvin = incoming.temperature_kelvin;
    }
    if !light_prop_approx(incoming.intensity, prev.intensity) {
        out.intensity = incoming.intensity;
    }
    if !light_prop_approx(incoming.range, prev.range) {
        out.range = incoming.range;
    }
    if !light_prop_approx(incoming.size, prev.size) {
        out.size = incoming.size;
    }
    if !light_prop_approx(incoming.inner_angle_deg, prev.inner_angle_deg) {
        out.inner_angle_deg = incoming.inner_angle_deg;
    }
    if !light_prop_approx(incoming.outer_angle_deg, prev.outer_angle_deg) {
        out.outer_angle_deg = incoming.outer_angle_deg;
    }
    if incoming.on != prev.on {
        out.on = incoming.on;
    }
    if incoming.cast_shadow != prev.cast_shadow {
        out.cast_shadow = incoming.cast_shadow;
    }
    if incoming.fixture_visible != prev.fixture_visible {
        out.fixture_visible = incoming.fixture_visible;
    }
    if incoming.light_only != prev.light_only {
        out.light_only = incoming.light_only;
    }
    out
}

fn upsert_live_light(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    ui_state: &mut UiState,
    payload: &LiveLightPayload,
) {
    let incoming = live_light_payload_to_state(payload, &ui_state.hidden_layers);
    let prev_skp = state.last_skp_lights.get(&payload.light_key).cloned();
    let preserved = state.preserved_light_overrides.remove(&payload.light_key);

    if let Some(idx) = ui_state
        .added_lights
        .iter()
        .position(|l| l.state.live_sync_key.as_deref() == Some(payload.light_key.as_str()))
    {
        let existing_state = ui_state.added_lights[idx].state.clone();
        let merged = merge_live_light_state(&existing_state, prev_skp.as_ref(), incoming.clone());
        state
            .live_light_layers
            .insert(payload.light_key.clone(), (payload.layer.clone(), merged.on));
        state
            .last_skp_lights
            .insert(payload.light_key.clone(), incoming);
        state
            .last_pushed_arunika_lights
            .insert(payload.light_key.clone(), merged.clone());
        if ui_state.added_lights[idx].state.kind != merged.kind {
            let new_idx = crate::lights::change_light_kind(
                commands,
                &mut assets.meshes,
                &mut assets.std_mats,
                &mut ui_state.added_lights,
                idx,
                merged.kind,
            );
            ui_state.added_lights[new_idx].state = merged;
            shift_light_indices_on_remove(ui_state, idx, Some(new_idx));
        } else {
            ui_state.added_lights[idx].state = merged;
        }
    } else {
        let final_state = if let Some(prev_override) = preserved {
            merge_live_light_state(&prev_override, prev_skp.as_ref(), incoming.clone())
        } else {
            incoming.clone()
        };
        state
            .live_light_layers
            .insert(payload.light_key.clone(), (payload.layer.clone(), final_state.on));
        state
            .last_skp_lights
            .insert(payload.light_key.clone(), incoming);
        state
            .last_pushed_arunika_lights
            .insert(payload.light_key.clone(), final_state.clone());
        crate::lights::spawn_light(
            commands,
            &mut assets.meshes,
            &mut assets.std_mats,
            &mut ui_state.added_lights,
            final_state,
        );
    }
}

fn remove_live_light(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    ui_state: &mut UiState,
    light_key: &str,
) {
    state.live_light_layers.remove(light_key);
    state.last_skp_lights.remove(light_key);
    state.preserved_light_overrides.remove(light_key);
    state.last_pushed_arunika_lights.remove(light_key);
    if let Some(idx) = ui_state
        .added_lights
        .iter()
        .position(|l| l.state.live_sync_key.as_deref() == Some(light_key))
    {
        crate::lights::despawn_light(commands, &mut ui_state.added_lights, idx);
        shift_light_indices_on_remove(ui_state, idx, None);
    }
}

fn clear_live_lights(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    ui_state: &mut UiState,
) {
    for l in &ui_state.added_lights {
        if let Some(key) = l.state.live_sync_key.as_ref() {
            if state.preserve_next_light_overrides {
                state
                    .preserved_light_overrides
                    .insert(key.clone(), l.state.clone());
            }
        }
    }
    for idx in (0..ui_state.added_lights.len()).rev() {
        if ui_state.added_lights[idx].state.live_sync_key.is_some() {
            crate::lights::despawn_light(commands, &mut ui_state.added_lights, idx);
            shift_light_indices_on_remove(ui_state, idx, None);
        }
    }
    state.live_light_layers.clear();
    if !state.preserve_next_light_overrides {
        state.last_skp_lights.clear();
        state.preserved_light_overrides.clear();
        state.last_pushed_arunika_lights.clear();
    }
}

fn refresh_live_light_layer_visibility(state: &LiveSyncState, ui_state: &mut UiState) {
    for light in &mut ui_state.added_lights {
        if let Some(key) = &light.state.live_sync_key {
            if let Some((layer, desired_on)) = state.live_light_layers.get(key) {
                let layer_vis = !ui_state.hidden_layers.iter().any(|h| h == layer);
                if !layer_vis {
                    light.state.on = false;
                } else {
                    light.state.on = *desired_on;
                }
            }
        }
    }
}

fn light_props_differ(a: &crate::lights::LightState, b: &crate::lights::LightState) -> bool {
    a.kind != b.kind
        || a.name != b.name
        || a.on != b.on
        || a.cast_shadow != b.cast_shadow
        || a.fixture_visible != b.fixture_visible
        || a.light_only != b.light_only
        || !light_vec3_approx(a.color, b.color)
        || !light_prop_approx(a.temperature_kelvin, b.temperature_kelvin)
        || !light_prop_approx(a.intensity, b.intensity)
        || !light_prop_approx(a.range, b.range)
        || !light_prop_approx(a.size, b.size)
        || !light_prop_approx(a.inner_angle_deg, b.inner_angle_deg)
        || !light_prop_approx(a.outer_angle_deg, b.outer_angle_deg)
}

fn push_arunika_light_props_to_sketchup(state: &mut LiveSyncState, ui_state: &UiState) {
    if state.active_conn_id.is_none() || state.blocking_initial_sync || state.paused {
        return;
    }
    let mut cmds = Vec::new();
    for light in &ui_state.added_lights {
        let Some(key) = light.state.live_sync_key.as_ref() else {
            continue;
        };
        let s = &light.state;
        let should_push = match state.last_pushed_arunika_lights.get(key) {
            Some(prev) => light_props_differ(s, prev),
            None => false,
        };
        if !should_push {
            continue;
        }
        let kind_str = match s.kind {
            crate::lights::LightKind::Point => "point",
            crate::lights::LightKind::Spot => "spot",
            crate::lights::LightKind::Rect => "rect",
            crate::lights::LightKind::Strip => "strip",
            crate::lights::LightKind::Disc => "disc",
        };
        let payload = serde_json::json!({
            "type": "set_light_props",
            "light_key": key,
            "name": s.name,
            "kind": kind_str,
            "on": s.on,
            "cast_shadow": s.cast_shadow,
            "fixture_visible": s.fixture_visible,
            "light_only": s.light_only,
            "color": s.color,
            "temperature_kelvin": s.temperature_kelvin,
            "intensity": s.intensity,
            "range": s.range,
            "size": s.size,
            "inner_angle_deg": s.inner_angle_deg,
            "outer_angle_deg": s.outer_angle_deg,
        });
        cmds.push((key.clone(), s.clone(), payload.to_string()));
    }
    for (key, s, cmd) in cmds {
        state.send_command(&cmd);
        state.last_pushed_arunika_lights.insert(key.clone(), s.clone());
        if let Some(skp) = state.last_skp_lights.get_mut(&key) {
            skp.kind = s.kind;
            skp.name = s.name.clone();
            skp.on = s.on;
            skp.cast_shadow = s.cast_shadow;
            skp.fixture_visible = s.fixture_visible;
            skp.light_only = s.light_only;
            skp.color = s.color;
            skp.temperature_kelvin = s.temperature_kelvin;
            skp.intensity = s.intensity;
            skp.range = s.range;
            skp.size = s.size;
            skp.inner_angle_deg = s.inner_angle_deg;
            skp.outer_angle_deg = s.outer_angle_deg;
        }
        if let Some((_layer, desired_on)) = state.live_light_layers.get_mut(&key) {
            *desired_on = s.on;
        }
    }
}

fn rebuild_model_info(state: &LiveSyncState, assets: &LiveSyncAssets, info: &mut ModelInfo, scene_label: &str) {
    let mut records: Vec<&LiveNodeRecord> = state.node_roots.values().collect();
    records.sort_by_key(|r| r.node_index);

    let mut total_tris = 0usize;
    let mut layer_counts: HashMap<String, usize> = HashMap::new();
    for lname in &state.known_layers {
        layer_counts.entry(lname.clone()).or_insert(0);
    }

    let mut nodes = Vec::with_capacity(records.len());
    let mut node_centroids = Vec::with_capacity(records.len());
    let mut node_bounds = Vec::with_capacity(records.len());
    let mut world_bounds: Option<(Vec3, Vec3)> = None;

    for rec in &records {
        total_tris += rec.tri_count;
        nodes.push((rec.name.clone(), rec.is_group, rec.tri_count));
        if let Some((lo, hi)) = rec.local_bounds {
            let (wlo, whi) = transform_aabb(lo, hi, &rec.world_transform);
            let c = (wlo + whi) * 0.5;
            node_centroids.push([c.x, c.y, c.z]);
            node_bounds.push([wlo.x, wlo.y, wlo.z, whi.x, whi.y, whi.z]);
            world_bounds = merge_bounds(world_bounds, Some((wlo, whi)));
        } else {
            let c = rec.world_transform.translation;
            node_centroids.push([c.x, c.y, c.z]);
            node_bounds.push([c.x, c.y, c.z, c.x, c.y, c.z]);
        }
        for (_, _, _, layer, _, tris) in &rec.parts {
            *layer_counts.entry(layer.clone()).or_insert(0) += *tris;
        }
    }

    let mut layers: Vec<(String, usize)> = layer_counts.into_iter().collect();
    layers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let texture_bytes: u64 = state.tex_cache.values().map(|(_, _, _, b, _)| *b).sum();
    let (bmin, bmax) = world_bounds.unwrap_or((Vec3::ZERO, Vec3::ZERO));

    info.triangles = total_tris;
    info.materials = assets.model_mats.0.len();
    info.textures = state.tex_cache.len();
    info.texture_bytes = texture_bytes;
    info.layers = layers;
    info.nodes = nodes;
    info.node_centroids = node_centroids;
    info.node_bounds = node_bounds;
    info.bounds_min = bmin.to_array();
    info.bounds_max = bmax.to_array();
    if !scene_label.is_empty() {
        info.file = scene_label.to_string();
    }
}

fn clear_whole_live_scene(
    commands: &mut Commands,
    state: &mut LiveSyncState,
    assets: &mut LiveSyncAssets,
    cleanup: &LiveSyncSceneCleanup,
    ui_state: &mut UiState,
) {
    for (ent, _) in cleanup.emissive_q.iter() {
        commands.entity(ent).despawn();
    }
    for ent in cleanup.model_q.iter() {
        commands.entity(ent).despawn();
    }
    for ent in cleanup.object_q.iter() {
        commands.entity(ent).despawn();
    }
    for ent in cleanup.group_q.iter() {
        commands.entity(ent).despawn();
    }
    for e in assets.model_mats.0.drain(..) {
        for part in e.parts {
            assets.meshes.remove(&part.mesh);
        }
        assets.std_mats.remove(&e.handle);
    }
    state.node_roots.clear();
    state.next_node_index = 0;
    state.mat_index_by_key.clear();
    state.pending_tex_keys.clear();
    state.def_mesh_cache.clear();
    state.def_cache_bytes = 0;
    prune_tex_cache(state, &assets.model_mats, ui_state.gpu_vram_total_mb.max(0.0) as u64);
    ui_state.selected = None;
    ui_state.selected_object = None;
    ui_state.selected_objects.clear();
    ui_state.selected_group = None;
    ui_state.groups.clear();
}

fn apply_camera_packet(
    orbit: &mut OrbitState,
    ui_state: &mut UiState,
    cam_t: Option<&mut Transform>,
    eye: [f32; 3],
    target: [f32; 3],
    fov_v_deg: f32,
    perspective: bool,
    two_point: bool,
    parallel_height_m: f32,
) {
    let (t, yaw, pitch, dist) = orbit_from_skp_camera(eye, target);
    orbit.target = t;
    orbit.yaw = yaw;
    orbit.pitch = if two_point { 0.0 } else { pitch };
    orbit.distance = dist;
    orbit.home = (t, yaw, orbit.pitch, dist);
    ui_state.pending_camera = None;
    ui_state.selected_custom_scene = None;

    let aspect = if ui_state.viewport_rect.height() > 1.0 {
        (ui_state.viewport_rect.width() / ui_state.viewport_rect.height()).clamp(0.5, 3.0)
    } else {
        16.0 / 9.0
    };
    let v_rad = fov_v_deg.clamp(10.0, 110.0).to_radians();
    let h_deg = (2.0 * ((v_rad * 0.5).tan() * aspect).atan().to_degrees()).clamp(25.0, 120.0);
    ui_state.fov_h_deg = h_deg;
    ui_state.focal_mm = 18.0 / (h_deg.to_radians() * 0.5).tan();

    if !perspective {
        ui_state.display_mode = DisplayMode::Parallel;
        ui_state.live_sync_parallel_height_m = if parallel_height_m > 0.01 {
            Some(parallel_height_m)
        } else {
            None
        };
    } else if two_point {
        ui_state.display_mode = DisplayMode::TwoPoint;
        ui_state.live_sync_parallel_height_m = None;
    } else {
        ui_state.live_sync_parallel_height_m = None;
        if matches!(
            ui_state.display_mode,
            DisplayMode::Parallel | DisplayMode::TwoPoint
        ) {
            ui_state.display_mode = DisplayMode::Perspective;
        }
    }

    if let Some(ct) = cam_t {
        ct.translation = orbit.position();
        ct.look_at(orbit.target, Vec3::Y);
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(windows)]
fn is_process_alive(pid: u32) -> bool {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    if pid == 0 {
        return false;
    }
    unsafe {
        let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
            return false;
        };
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &mut code).is_ok();
        let _ = CloseHandle(handle);
        ok && code == 259
    }
}

#[cfg(not(windows))]
fn is_process_alive(_pid: u32) -> bool {
    true
}

pub(crate) fn sync_live_bridge(
    mut commands: Commands,
    mut state: ResMut<LiveSyncState>,
    mut ui_state: ResMut<UiState>,
    mut orbit: ResMut<OrbitState>,
    mut info: ResMut<ModelInfo>,
    mut model_path: ResMut<ModelPath>,
    mut sun_settings: ResMut<SunSettings>,
    mut assets: LiveSyncAssets,
    mut cleanup: LiveSyncSceneCleanup,
    mut transforms: LiveSyncTransforms,
    mut live_hidden_q: Query<&mut LiveHidden>,
) {
    // 0. Forward Arunika top-bar Live Sync controls back to SketchUp.
    if ui_state.live_sync_toggle_pause_req {
        ui_state.live_sync_toggle_pause_req = false;
        state.paused = !state.paused;
        ui_state.live_sync_paused = state.paused;
        state.send_command(&format!(
            "{{\"type\":\"set_paused\",\"paused\":{}}}",
            state.paused
        ));
        notify(
            &mut ui_state,
            if state.paused {
                "Live Updates: Paused"
            } else {
                "Live Updates: Active"
            },
        );
    }
    if ui_state.live_sync_toggle_cam_req {
        ui_state.live_sync_toggle_cam_req = false;
        state.camera_sync_enabled = !state.camera_sync_enabled;
        ui_state.live_sync_camera_sync = state.camera_sync_enabled;
        state.send_command(&format!(
            "{{\"type\":\"set_camera_sync\",\"enabled\":{}}}",
            state.camera_sync_enabled
        ));
        notify(
            &mut ui_state,
            if state.camera_sync_enabled {
                "Camera Sync: ON"
            } else {
                "Camera Sync: OFF"
            },
        );
    }
    if ui_state.live_sync_toggle_sun_req {
        ui_state.live_sync_toggle_sun_req = false;
        state.sun_sync_enabled = !state.sun_sync_enabled;
        ui_state.live_sync_sun_sync = state.sun_sync_enabled;
        state.send_command(&format!(
            "{{\"type\":\"set_sun_sync\",\"enabled\":{}}}",
            state.sun_sync_enabled
        ));
        notify(
            &mut ui_state,
            if state.sun_sync_enabled {
                "Sun & Shadows Sync: ON"
            } else {
                "Sun & Shadows Sync: OFF"
            },
        );
    }
    if ui_state.live_sync_resync_req {
        ui_state.live_sync_resync_req = false;
        state.send_command("{\"type\":\"request_full_sync\"}");
        notify(&mut ui_state, "Requested full resync from SketchUp");
    }

    // Pause heartbeat timeout during long Studio / Tiled renders so renders never falsely drop connection.
    if ui_state.render_inflight {
        if state.last_seen.is_some() {
            state.last_seen = Some(Instant::now());
        }
        return;
    }

    if let Some(last) = state.last_seen {
        if last.elapsed() > Duration::from_secs(HEARTBEAT_TIMEOUT_SECS) {
            state.last_seen = None;
            state.active_conn_id = None;
            state.blocking_initial_sync = false;
            ui_state.loading = false;
            ui_state.live_sync_progress = None;
            if ui_state.live_sync_client.take().is_some() {
                notify(&mut ui_state, "SketchUp Live Sync disconnected (timeout)");
            }
            if let Some(pid) = state.linked_sketchup_pid {
                if !is_process_alive(pid) {
                    ui_state.close_confirmed = true;
                } else {
                    state.disconnect_pid_grace_until =
                        Some(Instant::now() + Duration::from_secs(3));
                }
            }
        }
    }

    if let Some(pid) = state.linked_sketchup_pid {
        if state.launched_by_sketchup
            || state.active_conn_id.is_some()
            || state.disconnect_pid_grace_until.is_some()
        {
            let should_poll = state
                .last_pid_poll
                .map_or(true, |t| t.elapsed() >= Duration::from_secs(1));
            if should_poll {
                state.last_pid_poll = Some(Instant::now());
                if !is_process_alive(pid) {
                    ui_state.close_confirmed = true;
                } else if let Some(deadline) = state.disconnect_pid_grace_until {
                    if Instant::now() >= deadline {
                        // User stopped Live Sync manually while keeping SketchUp open.
                        state.linked_sketchup_pid = None;
                        state.disconnect_pid_grace_until = None;
                    }
                }
            }
        }
    }

    poll_tex_worker_results(&mut state, &mut assets);
    if !state.pending_auto_pbr_mats.is_empty() {
        for mat_idx in state.pending_auto_pbr_mats.drain(..) {
            if !ui_state.auto_maps_queue.contains(&mat_idx) {
                ui_state.auto_maps_queue.push_back(mat_idx);
            }
        }
    }

    let mut incoming_batch = Vec::new();
    if let Some(mtx) = &state.rx {
        if let Ok(rx) = mtx.try_lock() {
            for _ in 0..512 {
                match rx.try_recv() {
                    Ok(m) => incoming_batch.push(m),
                    Err(_) => break,
                }
            }
        }
    }
    state.pending_msgs.extend(incoming_batch);

    let gpu_vram_mb = ui_state.gpu_vram_total_mb.max(0.0) as u64;
    let tracked_tex_bytes: u64 = state.tex_cache.values().map(|(_, _, _, b, _)| *b).sum();
    let max_side = effective_texture_max_side(
        gpu_vram_mb,
        ui_state.low_vram,
        tracked_tex_bytes,
        ui_state.max_gpu_texture_side,
    );
    let mut latest_cam: Option<(
        [f32; 3],
        [f32; 3],
        f32,
        bool,
        bool,
        f32,
    )> = None;

    let frame_start = Instant::now();
    let frame_budget = Duration::from_millis(if state.blocking_initial_sync {
        INITIAL_SYNC_BUDGET_MS
    } else {
        FRAME_SYNC_BUDGET_MS
    });
    let mut processed_msgs = 0usize;
    while let Some((conn_id, msg)) = state.pending_msgs.pop_front() {
        processed_msgs += 1;
        match msg {
            LiveSyncMsg::Hello {
                client,
                protocol_version: _,
                model_id: _,
                model_name,
                model_path: mp,
                pid,
            } => {
                let was_none = ui_state.live_sync_client.is_none();
                state.active_conn_id = Some(conn_id);
                state.last_seen = Some(Instant::now());
                if pid.is_some() {
                    state.linked_sketchup_pid = pid;
                }
                state.disconnect_pid_grace_until = None;
                ui_state.live_sync_client = Some(client.clone());
                if let Some(p) = mp {
                    if !p.is_empty() && model_path.0.as_os_str().is_empty() {
                        *model_path = ModelPath(std::path::PathBuf::from(p));
                    }
                }
                if !model_name.is_empty() && info.file == "(no model yet)" {
                    info.file = model_name;
                }
                if was_none {
                    notify(&mut ui_state, format!("Live Sync connected: {client}"));
                }
            }
            LiveSyncMsg::Ping { client, seq } => {
                state.active_conn_id = Some(conn_id);
                state.last_seen = Some(Instant::now());
                if ui_state.live_sync_client.is_none() {
                    ui_state.live_sync_client =
                        Some(client.unwrap_or_else(|| "SketchUp".to_string()));
                }
                state.send_ack(seq);
            }
            LiveSyncMsg::SketchupQuit { .. } => {
                if state.active_conn_id == Some(conn_id) || state.active_conn_id.is_none() {
                    state.last_seen = None;
                    state.active_conn_id = None;
                    state.blocking_initial_sync = false;
                    ui_state.loading = false;
                    ui_state.live_sync_progress = None;
                    ui_state.live_sync_client = None;
                    ui_state.close_confirmed = true;
                }
            }
            LiveSyncMsg::Disconnect => {
                if state.active_conn_id == Some(conn_id) || state.active_conn_id.is_none() {
                    state.last_seen = None;
                    state.active_conn_id = None;
                    state.blocking_initial_sync = false;
                    ui_state.loading = false;
                    ui_state.live_sync_progress = None;
                    if ui_state.live_sync_client.take().is_some() {
                        notify(&mut ui_state, "SketchUp Live Sync disconnected");
                    }
                    if let Some(pid) = state.linked_sketchup_pid {
                        if !is_process_alive(pid) {
                            ui_state.close_confirmed = true;
                        } else {
                            state.disconnect_pid_grace_until =
                                Some(Instant::now() + Duration::from_secs(3));
                        }
                    }
                }
            }
            LiveSyncMsg::SyncState {
                paused,
                camera_sync,
                sun_sync,
            } => {
                state.active_conn_id = Some(conn_id);
                state.last_seen = Some(Instant::now());
                state.paused = paused;
                state.camera_sync_enabled = camera_sync;
                state.sun_sync_enabled = sun_sync;
                ui_state.live_sync_paused = paused;
                ui_state.live_sync_camera_sync = camera_sync;
                ui_state.live_sync_sun_sync = sun_sync;
                notify(
                    &mut ui_state,
                    if paused {
                        "Live Sync: Paused"
                    } else {
                        "Live Sync: Active"
                    },
                );
            }
            LiveSyncMsg::CameraSync { enabled } => {
                state.last_seen = Some(Instant::now());
                state.camera_sync_enabled = enabled;
                ui_state.live_sync_camera_sync = enabled;
                notify(
                    &mut ui_state,
                    if enabled {
                        "Camera Sync: ON"
                    } else {
                        "Camera Sync: OFF"
                    },
                );
            }
            LiveSyncMsg::SunSync { enabled } => {
                state.last_seen = Some(Instant::now());
                state.sun_sync_enabled = enabled;
                ui_state.live_sync_sun_sync = enabled;
                notify(
                    &mut ui_state,
                    if enabled {
                        "Sun & Shadows Sync: ON"
                    } else {
                        "Sun & Shadows Sync: OFF"
                    },
                );
            }
            LiveSyncMsg::Camera {
                eye,
                target,
                fov_v_deg,
                perspective,
                two_point,
                parallel_height_m,
            } => {
                state.last_seen = Some(Instant::now());
                if ui_state.live_sync_client.is_none() {
                    ui_state.live_sync_client = Some("SketchUp".to_string());
                }
                if !state.paused && state.camera_sync_enabled {
                    let cam = (
                        eye,
                        target,
                        fov_v_deg,
                        perspective,
                        two_point,
                        parallel_height_m,
                    );
                    state.initial_camera_received = true;
                    if state.blocking_initial_sync {
                        state.pending_initial_camera = Some(cam);
                    } else {
                        latest_cam = Some(cam);
                    }
                }
            }
            LiveSyncMsg::SunUpdate {
                direction,
                north_deg,
                city,
                shadow_time_unix,
                tz_offset_h,
                display_shadows: _,
            } => {
                state.last_seen = Some(Instant::now());
                if state.suppress_next_sun_sync {
                    state.suppress_next_sun_sync = false;
                } else if !state.paused && state.sun_sync_enabled {
                    let v = CoreVec3::new(direction[0], direction[1], direction[2]);
                    if v.length_squared() > 1e-6 {
                        let (az, el) = sun_az_el_from_direction(v);
                        sun_settings.azimuth_deg = az;
                        sun_settings.elevation_deg = el;
                        ui_state.north_offset_deg = north_deg;
                        if let Some(unix) = shadow_time_unix {
                            let local_unix = (unix as f64 + tz_offset_h * 3600.0).max(0.0) as u64;
                            let (year, month, day, hour, minute, _) =
                                arunika_core::civil_from_unix(local_unix);
                            let sun_info = arunika_core::SunInfo {
                                direction: v.normalize(),
                                year,
                                month,
                                day,
                                hour,
                                minute,
                                city,
                                latitude: 0.0,
                                longitude: 0.0,
                                north_deg,
                                below_horizon: false,
                            };
                            ui_state.sun_file_time = Some(sun_info.time_label());
                            ui_state.sun_file_label = Some(sun_info.label());
                        }
                    }
                }
            }
            LiveSyncMsg::LayerStates {
                layers,
                hidden_layers,
            } => {
                state.last_seen = Some(Instant::now());
                if !layers.is_empty() {
                    state.known_layers = layers;
                }
                ui_state.hidden_layers = hidden_layers;
                refresh_live_light_layer_visibility(&state, &mut ui_state);
                state.model_dirty = true;
            }
            LiveSyncMsg::ScenesSync {
                scenes,
                selected_scene,
            } => {
                state.last_seen = Some(Instant::now());
                info.scenes = scenes
                    .into_iter()
                    .map(|sv| SceneView {
                        name: sv.name,
                        camera: sv.camera.map(|c| CameraView {
                            eye: CoreVec3::new(c.eye[0], c.eye[1], c.eye[2]),
                            target: CoreVec3::new(c.target[0], c.target[1], c.target[2]),
                            fov_deg: c.fov_v_deg,
                            perspective: c.perspective,
                            two_point: c.two_point,
                            parallel_height_m: c.parallel_height_m,
                        }),
                        hidden_layers: sv.hidden_layers,
                        sun: sv.sun.and_then(|s| {
                            let d = CoreVec3::new(s.direction[0], s.direction[1], s.direction[2]);
                            if d.length_squared() > 1e-6 {
                                Some(arunika_core::SunInfo {
                                    direction: d.normalize(),
                                    year: 2025,
                                    month: 6,
                                    day: 21,
                                    hour: 12,
                                    minute: 0,
                                    city: String::new(),
                                    latitude: 0.0,
                                    longitude: 0.0,
                                    north_deg: 0.0,
                                    below_horizon: d.z < 0.0,
                                })
                            } else {
                                None
                            }
                        }),
                    })
                    .collect();
                ui_state.selected_scene = selected_scene;
            }
            LiveSyncMsg::SceneBegin {
                name,
                model_id,
                model_path: mp,
                total_nodes,
                preserve_material_overrides,
            } => {
                state.active_conn_id = Some(conn_id);
                state.last_seen = Some(Instant::now());
                exit_render_mode(&mut ui_state);
                let resolved_mp = mp
                    .as_deref()
                    .filter(|p| !p.is_empty())
                    .map(resolve_live_sync_path);
                let same_path = resolved_mp
                    .as_deref()
                    .and_then(|p| {
                        state
                            .active_model_path
                            .as_deref()
                            .map(|prev| paths_match_model(p, prev))
                    })
                    .unwrap_or(false);
                let same_id = !model_id.is_empty()
                    && state.active_model_id.as_deref() == Some(model_id.as_str());
                let had_live_scene = !state.node_roots.is_empty() || !assets.model_mats.0.is_empty();
                let same_model = had_live_scene && (same_id || same_path);
                state.preserved_overrides.clear();
                if same_model || preserve_material_overrides {
                    let snaps: Vec<((String, &'static str), MaterialOverrideSnap)> = state
                        .mat_index_by_key
                        .iter()
                        .filter_map(|(key, &idx)| {
                            assets.model_mats.0.get(idx).and_then(|entry| {
                                if same_model || entry.user_edited {
                                    Some((key.clone(), MaterialOverrideSnap::from_entry(entry)))
                                } else {
                                    None
                                }
                            })
                        })
                        .collect();
                    state.preserved_overrides.extend(snaps);
                    state.preserve_next_light_overrides = true;
                } else {
                    state.mat_defs.clear();
                    state.rgba_cache.clear();
                    state.preserved_light_overrides.clear();
                    state.preserve_next_light_overrides = false;
                    state.initial_camera_received = false;
                    state.pending_initial_camera = None;
                }
                if !model_id.is_empty() {
                    state.active_model_id = Some(model_id);
                }
                if let Some(pb) = resolved_mp {
                    *model_path = ModelPath(pb.clone());
                    state.active_model_path = Some(pb.clone());
                    if !same_model {
                        state.pending_auto_config_path = Some(pb);
                    }
                }
                clear_whole_live_scene(&mut commands, &mut state, &mut assets, &cleanup, &mut ui_state);
                clear_live_lights(&mut commands, &mut state, &mut ui_state);
                state.blocking_initial_sync = true;
                state.blocking_scene_label = name.clone();
                state.reframe_after_commit = !same_model;
                ui_state.loading = true;
                ui_state.live_sync_progress = if total_nodes > 0 {
                    Some((0, total_nodes))
                } else {
                    None
                };
                ui_state.load_log = vec![format!("Live Sync: streaming {name}...")];
                notify(&mut ui_state, format!("Streaming Live Sync: {name}..."));
            }
            LiveSyncMsg::SceneProgress { done, total } => {
                state.last_seen = Some(Instant::now());
                ui_state.live_sync_progress = Some((done, total));
            }
            LiveSyncMsg::MaterialDef(payload) => {
                state.last_seen = Some(Instant::now());
                let cull = parse_cull(&payload.cull);
                let _ = upsert_live_material(
                    &mut state,
                    &mut assets,
                    &payload,
                    cull,
                    max_side,
                    false,
                );
                state.model_dirty = true;
            }
            LiveSyncMsg::MaterialDelta(payload) => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    let requested_cull = parse_cull(&payload.cull);
                    let mut updated_any = false;
                    for c in [CullMode::Both, CullMode::Front, CullMode::Back] {
                        if state
                            .mat_index_by_key
                            .contains_key(&(payload.name.clone(), cull_key_suffix(c)))
                        {
                            let _ = upsert_live_material(
                                &mut state,
                                &mut assets,
                                &payload,
                                c,
                                max_side,
                                true,
                            );
                            updated_any = true;
                        }
                    }
                    if !updated_any {
                        let _ = upsert_live_material(
                            &mut state,
                            &mut assets,
                            &payload,
                            requested_cull,
                            max_side,
                            true,
                        );
                    }
                    state.model_dirty = true;
                }
            }
            LiveSyncMsg::NodeClear {
                node_key,
                name,
                is_group,
                skp_matrix,
            } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    let was_empty = state.node_roots.is_empty();
                    let tr = skp_matrix
                        .as_ref()
                        .map(skp_matrix_to_bevy_transform)
                        .unwrap_or(Transform::IDENTITY);
                    cleanup_node_parts(&mut commands, &mut state, &mut assets, &cleanup, &node_key);
                    let root_ent = ensure_node_root(
                        &mut commands,
                        &mut state,
                        &node_key,
                        &name,
                        is_group,
                        tr,
                    );
                    if let Ok(mut t) = transforms.sets.p3().get_mut(root_ent) {
                        *t = tr;
                    }
                    if let Some(rec) = state.node_roots.get_mut(&node_key) {
                        rec.hidden = false;
                    }
                    set_root_live_hidden(&mut commands, &mut live_hidden_q, root_ent, false);
                    if was_empty && !state.blocking_initial_sync {
                        state.reframe_after_commit = true;
                    }
                    state.model_dirty = true;
                }
            }
            LiveSyncMsg::NodeTransform {
                node_key,
                skp_matrix,
            } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    let tr = skp_matrix_to_bevy_transform(&skp_matrix);
                    if let Some(rec) = state.node_roots.get_mut(&node_key) {
                        rec.world_transform = tr;
                        if let Ok(mut t) = transforms.sets.p3().get_mut(rec.root_entity) {
                            *t = tr;
                        }
                        state.model_dirty = true;
                    }
                }
            }
            LiveSyncMsg::NodeTransforms { items } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    for item in items {
                        let tr = skp_matrix_to_bevy_transform(&item.skp_matrix);
                        if let Some(rec) = state.node_roots.get_mut(&item.node_key) {
                            rec.world_transform = tr;
                            if let Ok(mut t) = transforms.sets.p3().get_mut(rec.root_entity) {
                                *t = tr;
                            }
                            state.model_dirty = true;
                        }
                    }
                }
            }
            LiveSyncMsg::NodeVisibilities { items } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    for item in items {
                        if let Some(rec) = state.node_roots.get_mut(&item.node_key) {
                            rec.hidden = item.hidden;
                            set_root_live_hidden(
                                &mut commands,
                                &mut live_hidden_q,
                                rec.root_entity,
                                item.hidden,
                            );
                            state.model_dirty = true;
                        }
                    }
                }
            }
            LiveSyncMsg::NodeRemove { node_key } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    remove_node_entirely(
                        &mut commands,
                        &mut state,
                        &mut assets,
                        &cleanup,
                        &node_key,
                    );
                }
            }
            LiveSyncMsg::NodeRemovePrefix { prefix } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    remove_nodes_by_prefix(
                        &mut commands,
                        &mut state,
                        &mut assets,
                        &cleanup,
                        &prefix,
                    );
                }
            }
            LiveSyncMsg::MeshPatch {
                node_key,
                name,
                replace_node,
                material,
                layer,
                cull,
                positions,
                normals,
                uvs,
            } => {
                let prepared = prepare_skp_mesh(&positions, &normals, &uvs);
                apply_prepared_mesh_patch(
                    &mut commands,
                    &mut state,
                    &mut assets,
                    &cleanup,
                    &mut live_hidden_q,
                    max_side,
                    node_key,
                    name,
                    replace_node,
                    material,
                    layer,
                    cull,
                    prepared,
                );
            }
            LiveSyncMsg::PreparedMeshPatch {
                node_key,
                name,
                replace_node,
                material,
                layer,
                cull,
                prepared,
            } => {
                apply_prepared_mesh_patch(
                    &mut commands,
                    &mut state,
                    &mut assets,
                    &cleanup,
                    &mut live_hidden_q,
                    max_side,
                    node_key,
                    name,
                    replace_node,
                    material,
                    layer,
                    cull,
                    prepared,
                );
            }
            LiveSyncMsg::DefMeshClear { def_key, rev } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    if let Some(old) = state.def_mesh_cache.remove(&def_key) {
                        state.def_cache_bytes = state.def_cache_bytes.saturating_sub(old.total_bytes);
                    }
                    state.def_use_seq = state.def_use_seq.wrapping_add(1);
                    let seq = state.def_use_seq;
                    state.def_mesh_cache.insert(
                        def_key,
                        CachedDef {
                            rev,
                            parts: Vec::new(),
                            total_bytes: 0,
                            last_used: seq,
                        },
                    );
                }
            }
            LiveSyncMsg::DefMeshPatch {
                def_key,
                rev,
                material,
                layer,
                cull,
                positions,
                normals,
                uvs,
            } => {
                let prepared = prepare_skp_mesh(&positions, &normals, &uvs);
                apply_prepared_def_mesh_patch(
                    &mut state,
                    &mut assets,
                    def_key,
                    rev,
                    material,
                    layer,
                    cull,
                    prepared,
                );
            }
            LiveSyncMsg::PreparedDefMeshPatch {
                def_key,
                rev,
                material,
                layer,
                cull,
                prepared,
            } => {
                apply_prepared_def_mesh_patch(
                    &mut state,
                    &mut assets,
                    def_key,
                    rev,
                    material,
                    layer,
                    cull,
                    prepared,
                );
            }
            LiveSyncMsg::InstanceUpsert {
                node_key,
                def_key,
                rev: _,
                name,
                is_group,
                skp_matrix,
                inherited_mat,
                inherited_layer,
                hidden,
            } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    let was_empty = state.node_roots.is_empty();
                    let tr = skp_matrix_to_bevy_transform(&skp_matrix);
                    cleanup_node_parts(&mut commands, &mut state, &mut assets, &cleanup, &node_key);
                    let root_ent = ensure_node_root(
                        &mut commands,
                        &mut state,
                        &node_key,
                        &name,
                        is_group,
                        tr,
                    );
                    if let Ok(mut t) = transforms.sets.p3().get_mut(root_ent) {
                        *t = tr;
                    }
                    if let Some(rec) = state.node_roots.get_mut(&node_key) {
                        rec.hidden = hidden;
                    }
                    set_root_live_hidden(&mut commands, &mut live_hidden_q, root_ent, hidden);
                    state.def_use_seq = state.def_use_seq.wrapping_add(1);
                    let seq = state.def_use_seq;
                    let cached_parts = state.def_mesh_cache.get_mut(&def_key).map(|def| {
                        def.last_used = seq;
                        def.parts.clone()
                    });
                    if let Some(parts) = cached_parts {
                        let vis = if hidden {
                            Visibility::Hidden
                        } else {
                            Visibility::Visible
                        };
                        for part in parts {
                            let resolved_mat = if part.material == INHERITED_MAT_TOKEN {
                                inherited_mat.as_deref().unwrap_or("Default").to_string()
                            } else {
                                part.material.clone()
                            };
                            let resolved_layer = if part.layer == INHERITED_LAYER_TOKEN {
                                inherited_layer.clone()
                            } else {
                                part.layer.clone()
                            };
                            let (mat_idx, mat_h) = ensure_material_for_patch(
                                &mut state,
                                &mut assets,
                                &resolved_mat,
                                part.cull,
                                max_side,
                            );
                            let ent = commands
                                .spawn((
                                    Mesh3d(part.mesh.clone()),
                                    MeshMaterial3d(mat_h),
                                    Transform::IDENTITY,
                                    vis,
                                    ModelMesh,
                                    LayerName(resolved_layer.clone()),
                                    LiveSyncNode {
                                        node_key: node_key.clone(),
                                    },
                                    ChildOf(root_ent),
                                ))
                                .id();
                            if let Some(entry) = assets.model_mats.0.get_mut(mat_idx) {
                                entry.parts.push(MatPart {
                                    entity: ent,
                                    mesh: part.mesh.clone(),
                                    uv_base: Arc::clone(&part.uv_base),
                                    orig_entry: mat_idx,
                                });
                            }
                            if let Some(rec) = state.node_roots.get_mut(&node_key) {
                                rec.parts.push((
                                    mat_idx,
                                    ent,
                                    part.mesh,
                                    resolved_layer,
                                    true,
                                    part.tri_count,
                                ));
                                rec.tri_count += part.tri_count;
                                rec.local_bounds = merge_bounds(rec.local_bounds, part.local_bounds);
                            }
                        }
                    }
                    if was_empty && !state.blocking_initial_sync {
                        state.reframe_after_commit = true;
                    }
                    state.model_dirty = true;
                }
            }
            LiveSyncMsg::UpdateBegin { seq: _ } => {
                state.last_seen = Some(Instant::now());
            }
            LiveSyncMsg::LightsClear => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    clear_live_lights(&mut commands, &mut state, &mut ui_state);
                }
            }
            LiveSyncMsg::LightUpsert(payload) => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    upsert_live_light(&mut commands, &mut state, &mut assets, &mut ui_state, &payload);
                }
            }
            LiveSyncMsg::LightRemove { light_key } => {
                state.last_seen = Some(Instant::now());
                if !state.paused {
                    remove_live_light(&mut commands, &mut state, &mut ui_state, &light_key);
                }
            }
            LiveSyncMsg::UpdateCommit { seq } => {
                state.last_seen = Some(Instant::now());
                state.model_dirty = true;
                prune_tex_cache(&mut state, &assets.model_mats, gpu_vram_mb);
                state.send_ack(seq);
            }
            LiveSyncMsg::SceneCommit { name, seq } => {
                state.last_seen = Some(Instant::now());
                state.blocking_initial_sync = false;
                state.preserve_next_light_overrides = false;
                state.blocking_scene_label = name.clone();
                ui_state.loading = false;
                ui_state.live_sync_progress = None;
                state.model_dirty = true;
                prune_tex_cache(&mut state, &assets.model_mats, gpu_vram_mb);
                state.send_ack(seq);
                let mut loaded_cfg_name: Option<String> = None;
                if let Some(skp_path) = state.pending_auto_config_path.take() {
                    if let Some(cfg_path) = crate::project::find_saved_config_for_model(
                        &skp_path,
                        &ui_state.recent_projects,
                    ) {
                        if let Ok(proj) = crate::project::load_from(&cfg_path) {
                            ui_state.project_path = Some(cfg_path.clone());
                            crate::project::push_recent(&mut ui_state.recent_projects, &cfg_path);
                            crate::project::apply_for_live_sync(
                                &proj,
                                &mut sun_settings,
                                &mut ui_state,
                                &mut orbit,
                                &mut assets.model_mats.0,
                                &mut assets.std_mats,
                                &mut assets.meshes,
                                &mut commands,
                                state.camera_sync_enabled,
                            );
                            state.suppress_next_sun_sync = true;
                            loaded_cfg_name = Some(
                                cfg_path
                                    .file_name()
                                    .map(|n| n.to_string_lossy().to_string())
                                    .unwrap_or_else(|| cfg_path.display().to_string()),
                            );
                        }
                    }
                }
                if latest_cam.is_none() && !state.paused && state.camera_sync_enabled {
                    latest_cam = state.pending_initial_camera.take();
                } else {
                    state.pending_initial_camera = None;
                }
                if let Some(fname) = loaded_cfg_name {
                    notify(&mut ui_state, format!("Live Sync ready: {name} · Loaded {fname}"));
                } else if !state.paused {
                    notify(&mut ui_state, format!("Live Sync ready: {name}"));
                }
            }
        }
        if processed_msgs >= 2 && frame_start.elapsed() >= frame_budget {
            break;
        }
    }

    if state.model_dirty {
        let rebuild_interval_ms = if state.blocking_initial_sync { 1000 } else { 250 };
        let allow_rebuild = (!state.blocking_initial_sync && state.pending_msgs.is_empty())
            || state
                .last_model_info_rebuild
                .map_or(true, |t| t.elapsed() >= Duration::from_millis(rebuild_interval_ms));
        if allow_rebuild {
            state.model_dirty = false;
            state.last_model_info_rebuild = Some(Instant::now());
            let label = state.blocking_scene_label.clone();
            rebuild_model_info(&state, &assets, &mut info, &label);
            if state.reframe_after_commit && info.triangles > 0 {
                state.reframe_after_commit = false;
                let bmin = Vec3::from_array(info.bounds_min);
                let bmax = Vec3::from_array(info.bounds_max);
                let centre_m = (bmin + bmax) * 0.5;
                let radius_m = ((bmax - bmin).length() * 0.5).max(5.0);
                let min_y_m = bmin.y;
                if let Ok(mut gt) = transforms.sets.p1().single_mut() {
                    gt.translation = Vec3::new(centre_m.x, min_y_m - 0.03, centre_m.z);
                    gt.scale = Vec3::splat(radius_m * 8.0);
                }
                if let Ok(mut et) = transforms.sets.p2().single_mut() {
                    et.translation = centre_m;
                    et.scale = Vec3::splat((radius_m * 6.0).max(10.0));
                }
                if let Ok(mut cfg) = cleanup.sun_q.single_mut() {
                    *cfg = sun_cascade_config(radius_m);
                }
                if !state.initial_camera_received && latest_cam.is_none() {
                    let yaw = 45f32.to_radians();
                    let pitch = 20f32.to_radians();
                    let distance = radius_m * 2.6 + 2.0;
                    orbit.target = centre_m;
                    orbit.yaw = yaw;
                    orbit.pitch = pitch;
                    orbit.distance = distance;
                    orbit.home = (centre_m, yaw, pitch, distance);
                    if let Ok(mut ct) = transforms.sets.p0().single_mut() {
                        ct.translation = orbit.position();
                        ct.look_at(orbit.target, Vec3::Y);
                    }
                }
            }
        }
    }

    if state.camera_sync_enabled && !state.paused && !state.blocking_initial_sync {
        if let Some((eye, target, fov_v_deg, perspective, two_point, parallel_height_m)) =
            latest_cam
        {
            if !ui_state.loading {
                let mut cam_q = transforms.sets.p0();
                let mut cam_t = cam_q.single_mut().ok();
                apply_camera_packet(
                    &mut orbit,
                    &mut ui_state,
                    cam_t.as_deref_mut(),
                    eye,
                    target,
                    fov_v_deg,
                    perspective,
                    two_point,
                    parallel_height_m,
                );
            }
        }
    }

    push_arunika_light_props_to_sketchup(&mut state, &ui_state);
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::app::{App, Update};

    fn test_app() -> (App, mpsc::Sender<(u64, LiveSyncMsg)>) {
        let mut app = App::new();
        let (state, tx) = LiveSyncState::with_test_channel();
        app.insert_resource(state);
        app.insert_resource(UiState::default());
        app.insert_resource(OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.3,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.3, 10.0),
            drag_started_in_viewport: true,
        });
        app.insert_resource(ModelInfo::default());
        app.insert_resource(ModelPath(std::path::PathBuf::new()));
        app.insert_resource(SunSettings {
            azimuth_deg: 135.0,
            elevation_deg: 45.0,
            intensity: 30_000.0,
            temperature_kelvin: 6500.0,
        });
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<Image>::default());
        app.insert_resource(ModelMaterials::default());
        app.world_mut().spawn((Camera3d::default(), MainCamera));
        app.world_mut().spawn((Ground, Transform::default()));
        app.world_mut().spawn((EnvProbe, Transform::default()));
        app.world_mut()
            .spawn((Sun, sun_cascade_config(5.0), Transform::default()));
        app.add_systems(Update, sync_live_bridge);
        (app, tx)
    }

    struct OneByteReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> Read for OneByteReader<'a> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() || buf.is_empty() {
                return Ok(0);
            }
            buf[0] = self.data[self.pos];
            self.pos += 1;
            Ok(1)
        }
    }

    #[test]
    fn binary_mesh_frame_parses_into_mesh_patch() {
        let pos: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let norm: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let hdr_json = r#"{"node_key":"ent_1","name":"Box","replace_node":true,"material":"Default","layer":"Wall","cull":"front","pos_floats":9,"norm_floats":9,"uv_floats":6}"#;
        let hdr_bytes = hdr_json.as_bytes();

        let mut wire = Vec::new();
        wire.extend_from_slice(BIN_MAGIC);
        wire.push(BIN_KIND_MESH_PATCH);
        wire.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        wire.extend_from_slice(hdr_bytes);
        for v in pos.iter().chain(norm.iter()).chain(uvs.iter()) {
            wire.extend_from_slice(&v.to_le_bytes());
        }

        let mut reader = BufReader::new(wire.as_slice());
        let msg = read_next_msg(&mut reader)
            .expect("io ok")
            .expect("binary frame");
        match msg {
            LiveSyncMsg::MeshPatch {
                node_key,
                layer,
                cull,
                positions,
                normals,
                uvs: out_uvs,
                ..
            } => {
                assert_eq!(node_key, "ent_1");
                assert_eq!(layer, "Wall");
                assert_eq!(cull, "front");
                assert_eq!(positions.len(), 9);
                assert_eq!(normals.len(), 9);
                assert_eq!(out_uvs.len(), 6);
            }
            other => panic!("unexpected msg: {other:?}"),
        }
    }

    #[test]
    fn binary_frame_parses_with_one_byte_chunked_reader() {
        let pos: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let norm: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs: Vec<f32> = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let hdr_json = r#"{"node_key":"ent_9","name":"Chunk","replace_node":false,"material":"Wood","pos_floats":9,"norm_floats":9,"uv_floats":6}"#;
        let hdr_bytes = hdr_json.as_bytes();

        let mut wire = Vec::new();
        wire.extend_from_slice(br#"{"type":"hello","client":"SketchUp 2027"}"#);
        wire.extend_from_slice(b"\r\n");
        wire.extend_from_slice(BIN_MAGIC);
        wire.push(BIN_KIND_MESH_PATCH);
        wire.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        wire.extend_from_slice(hdr_bytes);
        for v in pos.iter().chain(norm.iter()).chain(uvs.iter()) {
            wire.extend_from_slice(&v.to_le_bytes());
        }
        wire.extend_from_slice(br#"{"type":"update_commit","seq":42}"#);
        wire.extend_from_slice(b"\n");

        let mut reader = BufReader::with_capacity(
            1,
            OneByteReader {
                data: &wire,
                pos: 0,
            },
        );
        assert!(matches!(
            read_next_msg(&mut reader).unwrap().unwrap(),
            LiveSyncMsg::Hello { .. }
        ));
        assert!(matches!(
            read_next_msg(&mut reader).unwrap().unwrap(),
            LiveSyncMsg::MeshPatch { node_key, .. } if node_key == "ent_9"
        ));
        assert!(matches!(
            read_next_msg(&mut reader).unwrap().unwrap(),
            LiveSyncMsg::UpdateCommit { seq: Some(42) }
        ));
        assert!(read_next_msg(&mut reader).unwrap().is_none());
    }

    #[test]
    fn skp_matrix_to_bevy_transform_matches_point_conversion() {
        let skp_rot = Quat::from_euler(EulerRot::ZYX, 0.7, -0.35, 0.2);
        let skp_scale = Vec3::new(1.5, 2.0, 0.75);
        let skp_trans = Vec3::new(3.0, -4.0, 2.5);
        let m_skp = Mat4::from_scale_rotation_translation(skp_scale, skp_rot, skp_trans);
        let bevy_tr = skp_matrix_to_bevy_transform(&m_skp.to_cols_array());

        let local_skp = Vec3::new(1.2, -0.8, 2.1);
        let world_skp = m_skp.transform_point3(local_skp);
        let expected_bevy = skp_meters_to_bevy(world_skp.to_array());
        let actual_bevy = bevy_tr
            .to_matrix()
            .transform_point3(skp_meters_to_bevy(local_skp.to_array()));
        assert!(
            (expected_bevy - actual_bevy).length() < 1e-4,
            "expected {expected_bevy:?}, got {actual_bevy:?}"
        );
    }

    #[test]
    fn skp_arrays_build_valid_bevy_mesh() {
        let pos = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0];
        let norm = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let mesh = build_bevy_mesh_from_skp_arrays(&pos, &norm, &uvs).expect("valid mesh");
        assert_eq!(mesh.count_vertices(), 3);
        assert!(mesh.indices().is_none());
    }

    #[test]
    fn build_bevy_mesh_preserves_wire_uvs() {
        use bevy::render::mesh::VertexAttributeValues;
        let pos = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let norm = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let uvs = vec![0.25, 0.2, 0.75, 0.2, 0.25, 0.9];
        let mesh = build_bevy_mesh_from_skp_arrays(&pos, &norm, &uvs).expect("valid mesh");
        let Some(VertexAttributeValues::Float32x2(got)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!("missing UV_0");
        };
        assert_eq!(got.len(), 3);
        assert!((got[0][0] - 0.25).abs() < 1e-6 && (got[0][1] - 0.2).abs() < 1e-6);
        assert!((got[1][0] - 0.75).abs() < 1e-6 && (got[1][1] - 0.2).abs() < 1e-6);
        assert!((got[2][0] - 0.25).abs() < 1e-6 && (got[2][1] - 0.9).abs() < 1e-6);
    }

    #[test]
    fn live_sync_colorizes_base_texture_with_sketchup_hls() {
        let mut img = image::RgbaImage::new(2, 1);
        img.put_pixel(0, 0, image::Rgba([26, 204, 26, 255]));
        img.put_pixel(1, 0, image::Rgba([26, 204, 26, 255]));
        let tmp_dir = std::env::temp_dir().join("arunika_live_sync_hls_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let tex_path = tmp_dir.join("green.png");
        img.save(&tex_path).expect("save png");

        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "ShiftedGreen".to_string(),
                rgba: [0.8, 0.1, 0.1, 1.0],
                alpha: 1.0,
                colorized: true,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: false,
                roughness: 0.9,
                metallic: 0.0,
                texture_path: Some(tex_path.to_string_lossy().to_string()),
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        app.update();

        let mats = app.world().resource::<ModelMaterials>();
        assert_eq!(mats.0.len(), 1);
        assert_eq!(mats.0[0].albedo, [1.0, 1.0, 1.0]);
        let h = mats.0[0].base_tex.as_ref().expect("base_tex set");
        let images = app.world().resource::<Assets<Image>>();
        let bevy_img = images.get(h).expect("decoded image");
        let data = bevy_img.data.as_ref().expect("mip data");
        assert!(data[0] > 180 && data[1] < 40 && data[2] < 40, "shifted red: {:?}", &data[0..4]);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn material_def_not_clobbered_by_mesh_patch() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "BrushedBrass".to_string(),
                rgba: [0.85, 0.65, 0.25, 1.0],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: true,
                roughness: 0.22,
                metallic: 0.95,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::MeshPatch {
                node_key: "ent_1".to_string(),
                name: "Lamp".to_string(),
                replace_node: true,
                material: "BrushedBrass".to_string(),
                layer: "Fixtures".to_string(),
                cull: "both".to_string(),
                positions: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                uvs: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::UpdateCommit { seq: Some(1) },
        ))
        .unwrap();

        app.update();

        let mats = app.world().resource::<ModelMaterials>();
        assert_eq!(mats.0.len(), 1);
        let entry = &mats.0[0];
        assert!((entry.albedo[0] - 0.85).abs() < 1e-4);
        assert!((entry.roughness - 0.22).abs() < 1e-4);
        assert!((entry.metallic - 0.95).abs() < 1e-4);
        assert_eq!(entry.parts.len(), 1);
    }

    #[test]
    fn mesh_patch_populates_mat_parts_and_node_remove_frees_meshes() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::MeshPatch {
                node_key: "ent_42".to_string(),
                name: "Wall".to_string(),
                replace_node: true,
                material: "Plaster".to_string(),
                layer: "Walls".to_string(),
                cull: "both".to_string(),
                positions: vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0],
                normals: vec![0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0],
                uvs: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            },
        ))
        .unwrap();
        tx.send((1, LiveSyncMsg::UpdateCommit { seq: None })).unwrap();
        app.update();

        assert_eq!(app.world().resource::<Assets<Mesh>>().len(), 1);
        assert_eq!(app.world().resource::<ModelMaterials>().0[0].parts.len(), 1);
        assert_eq!(app.world().resource::<ModelInfo>().triangles, 1);

        tx.send((
            1,
            LiveSyncMsg::NodeRemove {
                node_key: "ent_42".to_string(),
            },
        ))
        .unwrap();
        app.update();

        assert_eq!(app.world().resource::<Assets<Mesh>>().len(), 0);
        assert_eq!(app.world().resource::<ModelMaterials>().0[0].parts.len(), 0);
        assert_eq!(app.world().resource::<ModelInfo>().triangles, 0);
    }

    #[test]
    fn node_transform_updates_root_without_replacing_mesh() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::NodeClear {
                node_key: "ent_7".to_string(),
                name: "Chair".to_string(),
                is_group: true,
                skp_matrix: None,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::MeshPatch {
                node_key: "ent_7".to_string(),
                name: "Chair".to_string(),
                replace_node: false,
                material: "Oak".to_string(),
                layer: "Furniture".to_string(),
                cull: "both".to_string(),
                positions: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                uvs: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            },
        ))
        .unwrap();
        app.update();

        let mesh_id_before = app.world().resource::<ModelMaterials>().0[0].parts[0]
            .mesh
            .id();
        let moved = Mat4::from_translation(Vec3::new(5.0, 2.0, 1.0));
        tx.send((
            1,
            LiveSyncMsg::NodeTransform {
                node_key: "ent_7".to_string(),
                skp_matrix: moved.to_cols_array(),
            },
        ))
        .unwrap();
        app.update();

        let mesh_id_after = app.world().resource::<ModelMaterials>().0[0].parts[0]
            .mesh
            .id();
        assert_eq!(mesh_id_before, mesh_id_after);
        let root_ent = app
            .world()
            .resource::<LiveSyncState>()
            .node_roots
            .get("ent_7")
            .unwrap()
            .root_entity;
        let tr = app.world().get::<Transform>(root_ent).unwrap();
        assert!((tr.translation - Vec3::new(5.0, 1.0, -2.0)).length() < 1e-4);
    }

    #[test]
    fn user_material_override_preserved_across_same_model_resync() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::SceneBegin {
                name: "Villa".to_string(),
                model_id: "uuid-1".to_string(),
                model_path: None,
                total_nodes: 1,
                preserve_material_overrides: true,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "Glass".to_string(),
                rgba: [0.8, 0.9, 0.95, 0.3],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: false,
                roughness: 0.15,
                metallic: 0.0,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::SceneCommit {
                name: "Villa".to_string(),
                seq: Some(1),
            },
        ))
        .unwrap();
        app.update();

        // User tunes transmission and clearcoat in Arunika Inspector
        {
            let mut mats = app.world_mut().resource_mut::<ModelMaterials>();
            mats.0[0].transmission = 0.88;
            mats.0[0].clearcoat = 0.7;
            mats.0[0].template = "Glass".to_string();
        }

        tx.send((
            1,
            LiveSyncMsg::SceneBegin {
                name: "Villa".to_string(),
                model_id: "uuid-1".to_string(),
                model_path: None,
                total_nodes: 1,
                preserve_material_overrides: true,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "Glass".to_string(),
                rgba: [0.8, 0.9, 0.95, 0.3],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: false,
                roughness: 0.15,
                metallic: 0.0,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::SceneCommit {
                name: "Villa".to_string(),
                seq: Some(2),
            },
        ))
        .unwrap();
        app.update();

        let mats = app.world().resource::<ModelMaterials>();
        assert!((mats.0[0].transmission - 0.88).abs() < 1e-4);
        assert!((mats.0[0].clearcoat - 0.7).abs() < 1e-4);
        assert_eq!(mats.0[0].template, "Glass");
    }

    #[test]
    fn camera_sync_applies_only_on_new_packet_and_supports_parallel_two_point() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::Camera {
                eye: [0.0, -10.0, 2.0],
                target: [0.0, 0.0, 2.0],
                fov_v_deg: 45.0,
                perspective: false,
                two_point: false,
                parallel_height_m: 12.5,
            },
        ))
        .unwrap();
        app.update();

        assert_eq!(
            app.world().resource::<UiState>().display_mode,
            DisplayMode::Parallel
        );
        assert_eq!(
            app.world().resource::<UiState>().live_sync_parallel_height_m,
            Some(12.5)
        );

        // User moves Arunika camera locally; idle update should NOT overwrite it back!
        app.world_mut().resource_mut::<OrbitState>().yaw = 1.23;
        app.update();
        assert!((app.world().resource::<OrbitState>().yaw - 1.23).abs() < 1e-5);

        tx.send((
            1,
            LiveSyncMsg::Camera {
                eye: [5.0, -5.0, 3.0],
                target: [0.0, 0.0, 0.0],
                fov_v_deg: 35.0,
                perspective: true,
                two_point: true,
                parallel_height_m: 0.0,
            },
        ))
        .unwrap();
        app.update();
        assert_eq!(
            app.world().resource::<UiState>().display_mode,
            DisplayMode::TwoPoint
        );
        assert!(app.world().resource::<OrbitState>().pitch.abs() < 1e-5);
    }

    #[test]
    fn sun_and_layer_sync_update_resources() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::SunUpdate {
                direction: [0.0, -0.7071, 0.7071],
                north_deg: 15.0,
                city: "Jakarta".to_string(),
                shadow_time_unix: Some(1_718_946_000),
                tz_offset_h: 7.0,
                display_shadows: true,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::LayerStates {
                layers: vec!["Default".to_string(), "Roof".to_string()],
                hidden_layers: vec!["Roof".to_string()],
            },
        ))
        .unwrap();
        app.update();

        let sun = app.world().resource::<SunSettings>();
        assert!((sun.elevation_deg - 45.0).abs() < 1.0);
        let ui = app.world().resource::<UiState>();
        assert!((ui.north_offset_deg - 15.0).abs() < 1e-4);
        assert_eq!(ui.hidden_layers, vec!["Roof".to_string()]);
        assert!(ui.sun_file_label.as_deref().unwrap_or("").contains("Jakarta"));
    }

    #[test]
    fn reverse_control_commands_write_json_to_client() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let client_read = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let (server_stream, _) = listener.accept().unwrap();

        let (mut app, _tx) = test_app();
        {
            let state = app.world().resource::<LiveSyncState>();
            let mut guard = state.active_writer.lock().unwrap();
            *guard = Some((1, server_stream));
        }
        {
            let mut ui = app.world_mut().resource_mut::<UiState>();
            ui.live_sync_toggle_pause_req = true;
            ui.live_sync_resync_req = true;
        }
        app.update();

        client_read
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut reader = BufReader::new(client_read);
        let mut l1 = String::new();
        let mut l2 = String::new();
        reader.read_line(&mut l1).unwrap();
        reader.read_line(&mut l2).unwrap();
        assert!(l1.contains("\"set_paused\""));
        assert!(l1.contains("true"));
        assert!(l2.contains("\"request_full_sync\""));
    }

    #[test]
    fn live_sync_light_upsert_kind_switch_layer_visibility_and_remove() {
        let (mut app, tx) = test_app();
        app.add_systems(Update, crate::lights::sync_added_lights.after(sync_live_bridge));

        // Seed a manual Arunika light that must NOT be removed by Luma Link clears.
        app.add_systems(
            bevy::app::Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                let mut manual = crate::lights::default_state(
                    crate::lights::LightKind::Point,
                    Vec3::new(0.0, 2.0, 0.0),
                );
                manual.name = "Manual Light".to_string();
                crate::lights::spawn_light(&mut commands, &mut meshes, &mut mats, &mut ui.added_lights, manual);
            },
        );
        app.update();

        // Upsert a Luma Link Spot light on layer "Lighting".
        tx.send((
            1,
            LiveSyncMsg::LightUpsert(LiveLightPayload {
                light_key: "luma_101".to_string(),
                definition_key: None,
                definition_name: None,
                name: "Key Spot".to_string(),
                kind: "spot".to_string(),
                position: [1.0, 2.0, 3.0],
                direction: [0.0, 0.0, -1.0],
                right_axis: Some([1.0, 0.0, 0.0]),
                color: [1.0, 0.8, 0.6],
                temperature_kelvin: 3200.0,
                intensity: 12000.0,
                range: 18.0,
                size: 0.25,
                inner_angle_deg: 10.0,
                outer_angle_deg: 50.0,
                on: true,
                fixture_visible: false,
                cast_shadow: true,
                light_only: false,
                layer: "Lighting".to_string(),
            }),
        ))
        .unwrap();
        app.update();

        {
            let ui = app.world().resource::<UiState>();
            assert_eq!(ui.added_lights.len(), 2);
            let linked = &ui.added_lights[1];
            assert_eq!(linked.state.name, "Key Spot");
            assert_eq!(linked.state.kind, crate::lights::LightKind::Spot);
            assert_eq!(linked.state.position, [1.0, 3.0, -2.0]);
            assert!((linked.state.direction[1] + 1.0).abs() < 1e-5);
            assert!(!linked.state.fixture_visible);
            assert!(app.world().get::<bevy::light::SpotLight>(linked.entity).is_some());
        }

        // Hide layer "Lighting" -> linked light turns off automatically.
        tx.send((
            1,
            LiveSyncMsg::LayerStates {
                layers: vec!["Default".to_string(), "Lighting".to_string()],
                hidden_layers: vec!["Lighting".to_string()],
            },
        ))
        .unwrap();
        app.update();
        assert!(!app.world().resource::<UiState>().added_lights[1].state.on);

        // Switch Spot -> Point via upsert while unhiding layer.
        tx.send((
            1,
            LiveSyncMsg::LayerStates {
                layers: vec!["Default".to_string(), "Lighting".to_string()],
                hidden_layers: vec![],
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::LightUpsert(LiveLightPayload {
                light_key: "luma_101".to_string(),
                definition_key: None,
                definition_name: None,
                name: "Key Bulb".to_string(),
                kind: "point".to_string(),
                position: [1.0, 2.0, 3.0],
                direction: [0.0, 0.0, -1.0],
                right_axis: None,
                color: [1.0, 1.0, 1.0],
                temperature_kelvin: 5000.0,
                intensity: 8000.0,
                range: 12.0,
                size: 0.2,
                inner_angle_deg: 0.0,
                outer_angle_deg: 45.0,
                on: true,
                fixture_visible: true,
                cast_shadow: true,
                light_only: false,
                layer: "Lighting".to_string(),
            }),
        ))
        .unwrap();
        app.update();

        {
            let ui = app.world().resource::<UiState>();
            assert_eq!(ui.added_lights.len(), 2);
            let linked = &ui.added_lights[1];
            assert_eq!(linked.state.kind, crate::lights::LightKind::Point);
            assert_eq!(linked.state.name, "Key Bulb");
            assert!(linked.state.on);
            assert!(app.world().get::<bevy::light::PointLight>(linked.entity).is_some());
        }

        // LightsClear only removes Luma Link lights, leaving manual light intact.
        tx.send((1, LiveSyncMsg::LightsClear)).unwrap();
        app.update();
        {
            let ui = app.world().resource::<UiState>();
            assert_eq!(ui.added_lights.len(), 1);
            assert_eq!(ui.added_lights[0].state.name, "Manual Light");
        }

        // Re-add then remove via LightRemove.
        tx.send((
            1,
            LiveSyncMsg::LightUpsert(LiveLightPayload {
                light_key: "luma_202".to_string(),
                definition_key: None,
                definition_name: None,
                name: "Temp".to_string(),
                kind: "point".to_string(),
                position: [0.0, 0.0, 2.0],
                direction: [0.0, 0.0, -1.0],
                right_axis: None,
                color: [1.0, 1.0, 1.0],
                temperature_kelvin: 4000.0,
                intensity: 5000.0,
                range: 10.0,
                size: 0.2,
                inner_angle_deg: 0.0,
                outer_angle_deg: 45.0,
                on: true,
                fixture_visible: false,
                cast_shadow: true,
                light_only: false,
                layer: "Default".to_string(),
            }),
        ))
        .unwrap();
        app.update();
        assert_eq!(app.world().resource::<UiState>().added_lights.len(), 2);

        tx.send((
            1,
            LiveSyncMsg::LightRemove {
                light_key: "luma_202".to_string(),
            },
        ))
        .unwrap();
        app.update();
        assert_eq!(app.world().resource::<UiState>().added_lights.len(), 1);
    }

    #[test]
    fn live_sync_strip_light_preserves_right_axis_from_skp() {
        let (mut app, tx) = test_app();
        app.add_systems(Update, crate::lights::sync_added_lights.after(sync_live_bridge));

        // SketchUp strip light rotated 90 deg around Z: local +X in SketchUp is [0, 1, 0],
        // local aim in SketchUp is [0, 0, -1].
        // In Bevy (x, z, -y), that becomes right_axis = [0, 0, -1], direction = [0, -1, 0].
        tx.send((
            1,
            LiveSyncMsg::LightUpsert(LiveLightPayload {
                light_key: "luma_strip_1".to_string(),
                definition_key: None,
                definition_name: None,
                name: "Linear Strip".to_string(),
                kind: "strip".to_string(),
                position: [0.0, 0.0, 2.5],
                direction: [0.0, 0.0, -1.0],
                right_axis: Some([0.0, 1.0, 0.0]),
                color: [1.0, 0.95, 0.9],
                temperature_kelvin: 4000.0,
                intensity: 10000.0,
                range: 15.0,
                size: 1.2,
                inner_angle_deg: 0.0,
                outer_angle_deg: 45.0,
                on: true,
                fixture_visible: false,
                cast_shadow: false,
                light_only: false,
                layer: "Default".to_string(),
            }),
        ))
        .unwrap();
        app.update();

        let ui = app.world().resource::<UiState>();
        let linked = &ui.added_lights[0];
        assert_eq!(linked.state.kind, crate::lights::LightKind::Strip);
        assert!((Vec3::from(linked.state.direction) - Vec3::NEG_Y).length() < 1e-5);
        assert!((Vec3::from(linked.state.right_axis.unwrap()) - Vec3::NEG_Z).length() < 1e-5);

        let tr = app.world().get::<Transform>(linked.entity).unwrap();
        let world_x = tr.rotation * Vec3::X;
        let world_fwd = tr.rotation * Vec3::NEG_Z;
        assert!((world_x - Vec3::NEG_Z).length() < 1e-5, "got world_x {world_x:?}");
        assert!((world_fwd - Vec3::NEG_Y).length() < 1e-5, "got world_fwd {world_fwd:?}");
    }

    #[test]
    fn live_sync_preserves_user_edited_materials_across_deltas_and_scene_begin() {
        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "FloorTile".to_string(),
                rgba: [0.6, 0.6, 0.6, 1.0],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: true,
                roughness: 0.75,
                metallic: 0.0,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        app.update();

        // User tunes roughness/metallic/emissive inside Arunika.
        {
            let mut mm = app.world_mut().resource_mut::<ModelMaterials>();
            mm.0[0].roughness = 0.12;
            mm.0[0].metallic = 0.85;
            mm.0[0].user_edited = true;
        }

        // Incoming MaterialDelta from SketchUp must not overwrite user edits.
        tx.send((
            1,
            LiveSyncMsg::MaterialDelta(LiveMaterialPayload {
                name: "FloorTile".to_string(),
                rgba: [0.6, 0.6, 0.6, 1.0],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: true,
                roughness: 0.90,
                metallic: 0.0,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        app.update();
        {
            let mm = app.world().resource::<ModelMaterials>();
            assert!((mm.0[0].roughness - 0.12).abs() < 1e-5);
            assert!((mm.0[0].metallic - 0.85).abs() < 1e-5);
        }

        // Even a SceneBegin reconnect on the same model must preserve overrides.
        tx.send((
            1,
            LiveSyncMsg::SceneBegin {
                name: "Kitchen.skp".to_string(),
                model_id: "kitchen_id".to_string(),
                model_path: Some("C:/Models/Kitchen.skp".to_string()),
                total_nodes: 0,
                preserve_material_overrides: true,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "FloorTile".to_string(),
                rgba: [0.6, 0.6, 0.6, 1.0],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: true,
                roughness: 0.88,
                metallic: 0.0,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        app.update();
        let mm = app.world().resource::<ModelMaterials>();
        assert!((mm.0[0].roughness - 0.12).abs() < 1e-5);
        assert!((mm.0[0].metallic - 0.85).abs() < 1e-5);
    }

    #[test]
    fn live_sync_hello_then_scene_begin_loads_saved_config_and_keeps_saved_sun() {
        let root = std::env::temp_dir().join(format!("arunika-ls-reopen-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let skp = root.join("Villa.skp");
        std::fs::write(&skp, b"skp").unwrap();
        let sidecar = skp.with_extension("anka");

        let mut saved = crate::project::ProjectFile::default();
        saved.model_path = Some(skp.to_string_lossy().to_string());
        saved.sun.elevation_deg = 12.0;
        saved.materials.push(crate::project::MaterialOverride {
            name: "Oak".to_string(),
            albedo: [0.22, 0.14, 0.08],
            roughness: 0.25,
            opacity: 1.0,
            metallic: 0.0,
            transmission: 0.0,
            subsurface: 0.0,
            alpha_mask: 0.0,
            clearcoat: 0.0,
            ior: 1.5,
            thickness: 0.0,
            attenuation_color: [1.0, 1.0, 1.0],
            attenuation_distance: 1.0,
            anisotropy_strength: 0.0,
            anisotropy_rotation_deg: 0.0,
            specular_tint: [0.0; 3],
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
            depth_on: false,
            depth_invert: true,
            base_map: None,
            normal_map: None,
            rough_map: None,
            metal_map: None,
            ao_map: None,
            depth_map: None,
            normal_auto: false,
            rough_auto: false,
            ao_auto: false,
            depth_auto: false,
            emissive: false,
            emissive_intensity: 0.0,
            emissive_range: 5.0,
            emissive_light_only: true,
            emissive_fixture_visible: true,
            emissive_cast_shadow: false,
            emissive_color: [1.0, 1.0, 1.0],
            cast_shadow: true,
            uv_stretch: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            uv_rotate_deg: 0.0,
            tex_scale: 1.0,
            tex_rot_deg: 0.0,
            uv_flip_h: false,
            uv_flip_v: false,
            triplanar_uv: false,
            edge_bevel_mm: 0.0,
            template: String::new(),
            arch_preset: None,
        });
        crate::project::save_to(&sidecar, &saved).unwrap();

        let (mut app, tx) = test_app();
        tx.send((
            1,
            LiveSyncMsg::Hello {
                client: "SketchUp 2024".to_string(),
                protocol_version: 2,
                model_id: "villa-id".to_string(),
                model_name: "Villa.skp".to_string(),
                model_path: Some(skp.to_string_lossy().to_string()),
                pid: None,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::SceneBegin {
                name: "Villa.skp".to_string(),
                model_id: "villa-id".to_string(),
                model_path: Some(skp.to_string_lossy().to_string()),
                total_nodes: 1,
                preserve_material_overrides: true,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::MaterialDef(LiveMaterialPayload {
                name: "Oak".to_string(),
                rgba: [0.9, 0.9, 0.9, 1.0],
                alpha: 1.0,
                colorized: false,
                colorize_type: 0,
                texture_precolorized: false,
                pbr: true,
                roughness: 0.9,
                metallic: 0.0,
                texture_path: None,
                metallic_texture_path: None,
                roughness_texture_path: None,
                normal_texture_path: None,
                normal_scale: 1.0,
                normal_flip_green: true,
                ao_texture_path: None,
                ao_strength: 1.0,
                cull: "both".to_string(),
            }),
        ))
        .unwrap();
        tx.send((1, LiveSyncMsg::SceneCommit { name: "Villa.skp".to_string(), seq: Some(1) }))
            .unwrap();
        tx.send((
            1,
            LiveSyncMsg::SunUpdate {
                direction: [0.0, -0.866, 0.5],
                north_deg: 0.0,
                city: "Boulder".to_string(),
                shadow_time_unix: None,
                tz_offset_h: 0.0,
                display_shadows: true,
            },
        ))
        .unwrap();
        app.update();

        let mm = app.world().resource::<ModelMaterials>();
        assert!((mm.0[0].roughness - 0.25).abs() < 1e-5, "saved config roughness must apply over initial SKP material");
        let sun = app.world().resource::<SunSettings>();
        assert!((sun.elevation_deg - 12.0).abs() < 1e-4, "saved sun elevation must survive initial post-commit SunUpdate");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hello_captures_sketchup_pid() {
        let (mut app, tx) = test_app();
        let line = br#"{"type":"hello","client":"SketchUp 2024","protocol_version":3,"model_id":"m1","model_name":"Test","pid":4242}"#;
        let msg: LiveSyncMsg = serde_json::from_slice(line).unwrap();
        tx.send((1, msg)).unwrap();
        app.update();
        let state = app.world().resource::<LiveSyncState>();
        assert_eq!(state.linked_sketchup_pid, Some(4242));
    }

    #[test]
    fn sketchup_quit_message_requests_clean_exit() {
        let (mut app, tx) = test_app();
        let hello: LiveSyncMsg = serde_json::from_slice(
            br#"{"type":"hello","client":"SketchUp 2024","protocol_version":3,"model_id":"m1","model_name":"Test","pid":999999}"#,
        )
        .unwrap();
        let quit: LiveSyncMsg =
            serde_json::from_slice(br#"{"type":"sketchup_quit","pid":999999}"#).unwrap();
        tx.send((1, hello)).unwrap();
        tx.send((1, quit)).unwrap();
        app.update();
        let ui = app.world().resource::<UiState>();
        assert!(ui.close_confirmed, "sketchup_quit must trigger clean AppExit");
        assert!(ui.live_sync_client.is_none());
    }

    fn make_test_light_payload(key: &str, pos_m: [f32; 3], intensity: f32) -> LiveLightPayload {
        LiveLightPayload {
            light_key: key.to_string(),
            definition_key: None,
            definition_name: None,
            name: "Point Light 1".to_string(),
            kind: "point".to_string(),
            position: pos_m,
            direction: [0.0, 0.0, -1.0],
            right_axis: Some([1.0, 0.0, 0.0]),
            color: [1.0, 0.9, 0.8],
            temperature_kelvin: 4000.0,
            intensity,
            range: 12.0,
            size: 0.16,
            inner_angle_deg: 0.0,
            outer_angle_deg: 45.0,
            on: true,
            fixture_visible: false,
            cast_shadow: false,
            light_only: false,
            layer: "Arunika Lights".to_string(),
        }
    }

    #[test]
    fn moving_light_in_sketchup_preserves_arunika_edited_props() {
        let (mut app, tx) = test_app();
        tx.send((1, LiveSyncMsg::LightUpsert(make_test_light_payload("light_1", [0.0, 0.0, 2.0], 500.0))))
            .unwrap();
        app.update();

        {
            let mut ui = app.world_mut().resource_mut::<UiState>();
            assert_eq!(ui.added_lights.len(), 1);
            let s = &mut ui.added_lights[0].state;
            s.intensity = 12_500.0;
            s.cast_shadow = true;
            s.light_only = true;
            s.fixture_visible = true;
            s.on = false;
            s.name = "Hero Pendant".to_string();
        }
        // Moving the light in SketchUp sends a new position while keeping SketchUp's original props unchanged.
        tx.send((1, LiveSyncMsg::LightUpsert(make_test_light_payload("light_1", [3.0, 1.0, 2.5], 500.0))))
            .unwrap();
        app.update();

        let ui = app.world().resource::<UiState>();
        let st = &ui.added_lights[0].state;
        assert!((st.position[0] - 3.0).abs() < 1e-4, "moved position must update");
        assert!((st.intensity - 12_500.0).abs() < 1e-4, "Arunika intensity must not reset on move");
        assert!(st.cast_shadow, "cast_shadow must not reset on move");
        assert!(st.light_only, "light_only must not reset on move");
        assert!(st.fixture_visible, "fixture_visible must not reset on move");
        assert!(!st.on, "on/off toggle must not reset on move");
        assert_eq!(st.name, "Hero Pendant", "custom name must not reset on move");
    }

    #[test]
    fn editing_light_intensity_in_sketchup_still_applies_delta() {
        let (mut app, tx) = test_app();
        tx.send((1, LiveSyncMsg::LightUpsert(make_test_light_payload("light_2", [0.0, 0.0, 2.0], 500.0))))
            .unwrap();
        app.update();

        {
            let mut ui = app.world_mut().resource_mut::<UiState>();
            ui.added_lights[0].state.cast_shadow = true;
        }
        tx.send((1, LiveSyncMsg::LightUpsert(make_test_light_payload("light_2", [0.0, 0.0, 2.0], 3_000.0))))
            .unwrap();
        app.update();

        let ui = app.world().resource::<UiState>();
        let st = &ui.added_lights[0].state;
        assert!((st.intensity - 3_000.0).abs() < 1e-4, "SketchUp intensity edit must apply");
        assert!(st.cast_shadow, "unchanged Arunika cast_shadow must remain true");
    }

    #[test]
    fn resync_preserve_overrides_keeps_light_properties() {
        let (mut app, tx) = test_app();
        tx.send((1, LiveSyncMsg::LightUpsert(make_test_light_payload("light_3", [1.0, 2.0, 3.0], 500.0))))
            .unwrap();
        app.update();

        {
            let mut ui = app.world_mut().resource_mut::<UiState>();
            ui.added_lights[0].state.intensity = 9_900.0;
            ui.added_lights[0].state.fixture_visible = true;
        }
        tx.send((
            1,
            LiveSyncMsg::SceneBegin {
                name: "Test".to_string(),
                model_id: "m1".to_string(),
                model_path: None,
                total_nodes: 0,
                preserve_material_overrides: true,
            },
        ))
        .unwrap();
        tx.send((1, LiveSyncMsg::LightsClear)).unwrap();
        tx.send((1, LiveSyncMsg::LightUpsert(make_test_light_payload("light_3", [1.0, 2.0, 3.0], 500.0))))
            .unwrap();
        tx.send((1, LiveSyncMsg::SceneCommit { name: "Test".to_string(), seq: Some(2) }))
            .unwrap();
        app.update();

        let ui = app.world().resource::<UiState>();
        assert_eq!(ui.added_lights.len(), 1);
        assert!((ui.added_lights[0].state.intensity - 9_900.0).abs() < 1e-4);
        assert!(ui.added_lights[0].state.fixture_visible);
    }

    #[test]
    fn compute_triangle_list_tangents_produces_unit_orthonormal_tangents() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let normals = [[0.0, 0.0, 1.0]; 6];
        let uvs = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ];
        let tangents = compute_triangle_list_tangents(&positions, &normals, &uvs);
        assert_eq!(tangents.len(), 6);
        for (idx, t) in tangents.iter().enumerate() {
            let tv = Vec3::new(t[0], t[1], t[2]);
            let nv = Vec3::from_array(normals[idx]);
            assert!((tv.length() - 1.0).abs() < 1e-4, "tangent must be unit length");
            assert!(tv.dot(nv).abs() < 1e-4, "tangent must be orthogonal to normal");
            assert!(t[3].abs() == 1.0, "handedness sign must be +-1");
        }
        assert!((tangents[0][0] - 1.0).abs() < 1e-4);
        assert!(tangents[0][1].abs() < 1e-4);
    }

    #[test]
    fn node_remove_prefix_removes_subtree_and_keeps_siblings() {
        let (mut app, tx) = test_app();
        for (key, name) in [
            ("100", "Parent"),
            ("100/20", "JarA"),
            ("100/20/1", "JarA_Lid"),
            ("100/200", "OtherGroup"),
        ] {
            tx.send((
                1,
                LiveSyncMsg::NodeClear {
                    node_key: key.to_string(),
                    name: name.to_string(),
                    is_group: true,
                    skp_matrix: None,
                },
            ))
            .unwrap();
        }
        app.update();

        tx.send((
            1,
            LiveSyncMsg::NodeRemovePrefix {
                prefix: "100/20".to_string(),
            },
        ))
        .unwrap();
        app.update();

        let state = app.world().resource::<LiveSyncState>();
        assert!(state.node_roots.contains_key("100"));
        assert!(!state.node_roots.contains_key("100/20"));
        assert!(!state.node_roots.contains_key("100/20/1"));
        assert!(state.node_roots.contains_key("100/200"));
    }

    #[test]
    fn node_transforms_batch_updates_multiple_nodes() {
        let (mut app, tx) = test_app();
        for key in ["10/1", "10/2"] {
            tx.send((
                1,
                LiveSyncMsg::NodeClear {
                    node_key: key.to_string(),
                    name: key.to_string(),
                    is_group: true,
                    skp_matrix: None,
                },
            ))
            .unwrap();
        }
        app.update();

        let mat_a = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            4.0, 0.0, 0.0, 1.0,
        ];
        let mat_b = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 2.0, 3.0, 1.0,
        ];
        tx.send((
            1,
            LiveSyncMsg::NodeTransforms {
                items: vec![
                    NodeTransformItem {
                        node_key: "10/1".to_string(),
                        skp_matrix: mat_a,
                    },
                    NodeTransformItem {
                        node_key: "10/2".to_string(),
                        skp_matrix: mat_b,
                    },
                ],
            },
        ))
        .unwrap();
        app.update();

        let state = app.world().resource::<LiveSyncState>();
        assert_eq!(state.node_roots["10/1"].world_transform.translation, Vec3::new(4.0, 0.0, 0.0));
        assert_eq!(state.node_roots["10/2"].world_transform.translation, Vec3::new(0.0, 3.0, -2.0));
    }

    #[test]
    fn node_visibilities_and_instance_hidden_drive_mesh_visibility() {
        let (mut app, tx) = test_app();
        app.add_systems(Update, crate::sync_mesh_visibility.after(sync_live_bridge));

        tx.send((
            1,
            LiveSyncMsg::DefMeshClear {
                def_key: "def_vis".to_string(),
                rev: 1,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::DefMeshPatch {
                def_key: "def_vis".to_string(),
                rev: 1,
                material: "Default".to_string(),
                layer: "Layer0".to_string(),
                cull: "both".to_string(),
                positions: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                normals: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                uvs: vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::InstanceUpsert {
                node_key: "p10/p20".to_string(),
                def_key: "def_vis".to_string(),
                rev: 1,
                name: "DisplayCase".to_string(),
                is_group: false,
                skp_matrix: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                    1.0,
                ],
                inherited_mat: None,
                inherited_layer: "Layer0".to_string(),
                hidden: true,
            },
        ))
        .unwrap();
        app.update();
        app.update();

        let part_ent = app.world().resource::<LiveSyncState>().node_roots["p10/p20"].parts[0].1;
        assert_eq!(
            *app.world().get::<Visibility>(part_ent).unwrap(),
            Visibility::Hidden,
            "instance_upsert(hidden: true) must stay Hidden even after sync_mesh_visibility"
        );

        tx.send((
            1,
            LiveSyncMsg::NodeVisibilities {
                items: vec![NodeVisibilityItem {
                    node_key: "p10/p20".to_string(),
                    hidden: false,
                }],
            },
        ))
        .unwrap();
        app.update();
        app.update();

        assert_eq!(
            app.world().resource::<LiveSyncState>().node_roots["p10/p20"].parts[0].1,
            part_ent,
            "unhide must keep the same spawned mesh entity"
        );
        assert_eq!(
            *app.world().get::<Visibility>(part_ent).unwrap(),
            Visibility::Visible,
            "node_visibilities(hidden: false) must flip mesh to Visible"
        );

        tx.send((
            1,
            LiveSyncMsg::NodeVisibilities {
                items: vec![NodeVisibilityItem {
                    node_key: "p10/p20".to_string(),
                    hidden: true,
                }],
            },
        ))
        .unwrap();
        app.update();
        app.update();

        assert_eq!(
            *app.world().get::<Visibility>(part_ent).unwrap(),
            Visibility::Hidden,
            "node_visibilities(hidden: true) must flip the same mesh entity back to Hidden"
        );
    }

    #[test]
    fn compute_tangents_opengl_handedness_and_zero_uv_fallback() {
        // +Z quad with Bevy top-left UV origin:
        // p0=(0,0,0) uv=(0,1) bottom-left, p1=(1,0,0) uv=(1,1) bottom-right,
        // p2=(0,1,0) uv=(0,0) top-left.
        // dP/du = +X, dP/dv = -Y (since V increases downward in image).
        // OpenGL +Y bitangent is -dP/dv = +Y, and cross(N=+Z, T=+X) = +Y -> w must be +1.0.
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let nrm = vec![[0.0, 0.0, 1.0]; 3];
        let uv = vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
        let tangents = compute_triangle_list_tangents(&pos, &nrm, &uv);
        assert_eq!(tangents.len(), 3);
        for t in &tangents {
            assert!(t[0] > 0.99 && t[1].abs() < 1e-4 && t[2].abs() < 1e-4, "expected T=+X, got {t:?}");
            assert!((t[3] - 1.0).abs() < 1e-4, "expected w=+1.0 for OpenGL +Y, got {}", t[3]);
        }

        // Untextured/zero-UV mesh still gets valid finite tangents.
        let prepared = prepare_skp_mesh(
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .expect("prepared mesh");
        assert!(prepared.mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT));
    }

    #[test]
    fn compute_indexed_tangents_produces_unit_orthonormal_tangents() {
        // Two-triangle +Z quad sharing vertices 1 and 2 via indexed triangle list.
        let pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let nrm = vec![[0.0, 0.0, 1.0]; 4];
        let uv = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let indices = vec![0, 1, 2, 0, 2, 3];
        let tangents = compute_indexed_tangents(&pos, &nrm, &uv, &indices);
        assert_eq!(tangents.len(), 4);
        for (i, t) in tangents.iter().enumerate() {
            let tv = Vec3::new(t[0], t[1], t[2]);
            let nv = Vec3::from_array(nrm[i]);
            assert!((tv.length() - 1.0).abs() < 1e-4, "non-unit tangent {t:?}");
            assert!(tv.dot(nv).abs() < 1e-4, "tangent not orthogonal to normal");
            assert!(t[0] > 0.99, "expected T=+X, got {t:?}");
            assert!((t[3] - 1.0).abs() < 1e-4, "expected w=+1.0, got {}", t[3]);
        }
    }

    #[test]
    fn live_sync_section_scene_to_perspective_scene_restores_all_hidden_geometry_and_projection() {
        let (mut app, tx) = test_app();
        app.add_systems(Update, crate::sync_mesh_visibility.after(sync_live_bridge));

        let id_mat = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let one_tri_pos = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let one_tri_nrm = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let one_tri_uv = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let two_tri_pos = vec![
            0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0,
            0.0,
        ];
        let two_tri_nrm = [0.0f32, 0.0, 1.0].repeat(6);
        let two_tri_uv = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0];

        // 1. Start Live Sync on a SketchUp Section Scene (parallel ortho camera + hidden layer + hidden nodes + partial faces).
        tx.send((
            1,
            LiveSyncMsg::LayerStates {
                layers: vec!["Default".to_string(), "Roof".to_string()],
                hidden_layers: vec!["Roof".to_string()],
            },
        ))
        .unwrap();
        for (def_key, rev, pos, nrm, uv) in [
            ("def_wall", 1u64, one_tri_pos.clone(), one_tri_nrm.clone(), one_tri_uv.clone()),
            ("def_ceil", 1u64, one_tri_pos.clone(), one_tri_nrm.clone(), one_tri_uv.clone()),
            ("def_part", 1u64, one_tri_pos.clone(), one_tri_nrm.clone(), one_tri_uv.clone()),
        ] {
            tx.send((1, LiveSyncMsg::DefMeshClear { def_key: def_key.to_string(), rev }))
                .unwrap();
            tx.send((
                1,
                LiveSyncMsg::DefMeshPatch {
                    def_key: def_key.to_string(),
                    rev,
                    material: "Default".to_string(),
                    layer: INHERITED_LAYER_TOKEN.to_string(),
                    cull: "both".to_string(),
                    positions: pos,
                    normals: nrm,
                    uvs: uv,
                },
            ))
            .unwrap();
        }
        tx.send((
            1,
            LiveSyncMsg::InstanceUpsert {
                node_key: "Wall".to_string(),
                def_key: "def_wall".to_string(),
                rev: 1,
                name: "Wall".to_string(),
                is_group: true,
                skp_matrix: id_mat,
                inherited_mat: None,
                inherited_layer: "Roof".to_string(),
                hidden: false,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::InstanceUpsert {
                node_key: "Ceiling".to_string(),
                def_key: "def_ceil".to_string(),
                rev: 1,
                name: "Ceiling".to_string(),
                is_group: true,
                skp_matrix: id_mat,
                inherited_mat: None,
                inherited_layer: "Default".to_string(),
                hidden: true,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::InstanceUpsert {
                node_key: "Partition".to_string(),
                def_key: "def_part".to_string(),
                rev: 1,
                name: "Partition".to_string(),
                is_group: true,
                skp_matrix: id_mat,
                inherited_mat: None,
                inherited_layer: "Default".to_string(),
                hidden: false,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::NodeClear {
                node_key: "ShearedBeam".to_string(),
                name: "ShearedBeam".to_string(),
                is_group: true,
                skp_matrix: Some(id_mat),
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::NodeVisibilities {
                items: vec![NodeVisibilityItem {
                    node_key: "ShearedBeam".to_string(),
                    hidden: true,
                }],
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::Camera {
                eye: [0.0, -10.0, 5.0],
                target: [0.0, 0.0, 1.5],
                fov_v_deg: 35.0,
                perspective: false,
                two_point: false,
                parallel_height_m: 12.0,
            },
        ))
        .unwrap();
        app.update();
        app.update();

        {
            let ui = app.world().resource::<UiState>();
            assert_eq!(ui.display_mode, DisplayMode::Parallel);
            let st = app.world().resource::<LiveSyncState>();
            let wall_ent = st.node_roots["Wall"].parts[0].1;
            let ceil_ent = st.node_roots["Ceiling"].parts[0].1;
            assert_eq!(*app.world().get::<Visibility>(wall_ent).unwrap(), Visibility::Hidden);
            assert_eq!(*app.world().get::<Visibility>(ceil_ent).unwrap(), Visibility::Hidden);
            assert!(st.node_roots["ShearedBeam"].hidden);
        }

        // 2. Switch back to Perspective scene without section: layers unhide, hidden nodes unhide,
        //    baked node streams real mesh with replace_node=true, partial def restores all faces, camera returns to Perspective.
        tx.send((
            1,
            LiveSyncMsg::LayerStates {
                layers: vec!["Default".to_string(), "Roof".to_string()],
                hidden_layers: vec![],
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::NodeVisibilities {
                items: vec![NodeVisibilityItem {
                    node_key: "Ceiling".to_string(),
                    hidden: false,
                }],
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::PreparedMeshPatch {
                node_key: "ShearedBeam".to_string(),
                name: "ShearedBeam".to_string(),
                replace_node: true,
                material: "Default".to_string(),
                layer: "Default".to_string(),
                cull: "both".to_string(),
                prepared: prepare_skp_mesh(&one_tri_pos, &one_tri_nrm, &one_tri_uv),
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::DefMeshClear {
                def_key: "def_part".to_string(),
                rev: 2,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::DefMeshPatch {
                def_key: "def_part".to_string(),
                rev: 2,
                material: "Default".to_string(),
                layer: INHERITED_LAYER_TOKEN.to_string(),
                cull: "both".to_string(),
                positions: two_tri_pos,
                normals: two_tri_nrm,
                uvs: two_tri_uv,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::InstanceUpsert {
                node_key: "Partition".to_string(),
                def_key: "def_part".to_string(),
                rev: 2,
                name: "Partition".to_string(),
                is_group: true,
                skp_matrix: id_mat,
                inherited_mat: None,
                inherited_layer: "Default".to_string(),
                hidden: false,
            },
        ))
        .unwrap();
        tx.send((
            1,
            LiveSyncMsg::Camera {
                eye: [6.0, -8.0, 3.0],
                target: [0.0, 0.0, 1.5],
                fov_v_deg: 35.0,
                perspective: true,
                two_point: false,
                parallel_height_m: 0.0,
            },
        ))
        .unwrap();
        app.update();
        app.update();

        let ui = app.world().resource::<UiState>();
        assert_eq!(ui.display_mode, DisplayMode::Perspective);
        assert!(ui.live_sync_parallel_height_m.is_none());
        assert!(ui.hidden_layers.is_empty());

        let st = app.world().resource::<LiveSyncState>();
        for key in ["Wall", "Ceiling", "ShearedBeam", "Partition"] {
            let rec = &st.node_roots[key];
            assert!(!rec.hidden, "{key} root must be unhidden");
            assert!(!rec.parts.is_empty(), "{key} must have loaded mesh parts");
            let ent = rec.parts[0].1;
            assert_eq!(
                *app.world().get::<Visibility>(ent).unwrap(),
                Visibility::Visible,
                "{key} mesh must be Visible after returning to Perspective scene"
            );
        }
        assert_eq!(st.node_roots["Partition"].tri_count, 2, "restored partition must carry full triangles");
        let info = app.world().resource::<ModelInfo>();
        assert_eq!(info.triangles, 5, "total model triangles must equal Wall(1)+Ceiling(1)+ShearedBeam(1)+Partition(2)");
    }

    #[test]
    fn wine_drive_paths_translate_to_unix_paths() {
        let wp = std::path::Path::new("/home/alice/.wine-sketchup");
        let home = std::path::Path::new("/home/alice");

        assert_eq!(
            translate_wine_path_for_unix(
                r"Z:\tmp\arunika_live_sync_tex\abc123\base.png",
                Some(wp),
                Some(home)
            ),
            Some(std::path::PathBuf::from("/tmp/arunika_live_sync_tex/abc123/base.png"))
        );
        assert_eq!(
            translate_wine_path_for_unix("z:/home/alice/Models/House.skp", None, None),
            Some(std::path::PathBuf::from("/home/alice/Models/House.skp"))
        );
        assert_eq!(
            translate_wine_path_for_unix(
                r"C:\users\alice\AppData\Local\Temp\tex.png",
                Some(wp),
                Some(home)
            ),
            Some(wp.join("drive_c").join("users/alice/AppData/Local/Temp/tex.png"))
        );
        assert_eq!(
            translate_wine_path_for_unix(r"C:\Projects\Room.skp", None, Some(home)),
            Some(home.join(".wine").join("drive_c").join("Projects/Room.skp"))
        );
        assert_eq!(
            translate_wine_path_for_unix("/tmp/native_tex.png", Some(wp), Some(home)),
            None
        );
    }
}
