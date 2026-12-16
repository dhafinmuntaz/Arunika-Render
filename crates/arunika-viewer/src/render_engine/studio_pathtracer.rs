//! Backend 2 (Option C - Phase 3): Studio Progressive Path Tracer in the Viewer.
//!
//! - Syncs the live Bevy scene (smooth-normal mesh + UV + transform
//!   + layer/object visibility + material overrides + textures + artificial lights
//!   + sun/sky/ground) into `PtScene` for `arunika-pathtracer`.
//! - Runs on a background thread (`rayon`), streaming progressive previews
//!   every 4 SPP straight to the viewport via `studio_ui_overlay`.
//! - Supports `Stop & Save Now` (save the current result) and `Cancel`,
//!   followed by Linear HDR OIDN + Tone Mapping + Post + Watermark + verified atomic
//!   save to PNG/EXR + `LatestRenderBuffer` cache.

use crate::arunika_ui::{
    self, notify, GroundKind, ModelMaterials, RenderJobPhase, RenderMode, RenderQuality, SkyMode,
    UiState,
};
use crate::lights::{kelvin_to_rgb, LightKind};
use crate::post::ExportPost;
use crate::render_engine::buffer::{HdrImage, HdrPostStack, ToneMapMode};
use crate::render_engine::fsm::{RenderEngineKind, RenderJobFsm};
use crate::render_engine::LatestRenderBuffer;
use crate::{
    base_rgba, close_render_preview, effective_denoise_studio, export_post_for_quality,
    ground_base_color, log_render_event, mark_queue_entry, reset_render_progress,
    CleanShotRequest, Ground, MainCamera, ModelMesh, SunSettings,
};
use arunika_pathtracer::studio::{
    render_studio_progressive, PtCamera, PtEnvironment, PtLight, PtLightKind, PtMaterial, PtScene,
    PtSkyMode, PtSkyParams, PtTriangle, StudioOutput, StudioRenderConfig,
};
use bevy::asset::AssetId;
use bevy::ecs::system::SystemParam;
use bevy::math::Affine2;
use bevy::pbr::DistanceFog;
use bevy::post_process::dof::DepthOfField;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, Mesh, VertexAttributeValues};
use bevy_egui::{egui, EguiContexts};
use glam::{Vec2 as PtVec2, Vec3 as PtVec3};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};

enum LivePtMsg {
    Progress {
        hash: u64,
        spp_done: u32,
        target_spp: u32,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        denoised: bool,
    },
    Done,
}

#[inline]
fn to_pt3(v: Vec3) -> PtVec3 {
    PtVec3::new(v.x, v.y, v.z)
}

#[inline]
fn srgb3_to_pt(c: [f32; 3]) -> PtVec3 {
    let lin = Color::srgb(c[0], c[1], c[2]).to_linear();
    PtVec3::new(lin.red, lin.green, lin.blue)
}

#[inline]
fn to_pt2(v: Vec2) -> PtVec2 {
    PtVec2::new(v.x, v.y)
}

enum StudioMsg {
    Progress {
        spp_done: u32,
        target_spp: u32,
        width: u32,
        height: u32,
        rgba_srgb_preview: Vec<u8>,
    },
    Finished(StudioOutput),
    Cancelled,
}

struct StudioFinalizeOk {
    hdr: HdrImage,
    warnings: Vec<String>,
    spp_done: u32,
    backend_used: &'static str,
    is_exr: bool,
    out: PathBuf,
    queue_entry: Option<usize>,
    safe_frame_norm: Option<[f32; 4]>,
}

/// Resource controlling the Dual Engine (Realtime Tiled vs Studio Path Trace)
/// and the status of the Studio job currently running on the background thread.
#[derive(Resource)]
pub(crate) struct StudioPathTraceJob {
    pub(crate) engine: RenderEngineKind,
    pub(crate) spp_override: Option<u32>,
    pub(crate) max_bounces: u32,
    pub(crate) fsm: RenderJobFsm,
    pub(crate) active: Option<CleanShotRequest>,
    pub(crate) spp_done: u32,
    pub(crate) target_spp: u32,
    pub(crate) started_at: f32,
    pub(crate) tonemap: ToneMapMode,
    post_stack_at_start: HdrPostStack,
    safe_frame_at_start: Option<[f32; 4]>,
    rx: Option<Mutex<mpsc::Receiver<StudioMsg>>>,
    cancel_flag: Arc<AtomicBool>,
    finish_early_flag: Arc<AtomicBool>,
    finalize_cancel: Arc<AtomicBool>,
    finalize_rx: Option<Mutex<mpsc::Receiver<Result<StudioFinalizeOk, String>>>>,
    preview_pixels: Option<(u32, u32, Vec<u8>)>,
    preview_tex: Option<egui::TextureHandle>,
    preview_dirty: bool,
    backend_label: &'static str,
    pub(crate) live_pt_enabled: bool,
    live_last_hash: u64,
    live_idle_secs: f32,
    live_active_hash: u64,
    live_cancel: Option<Arc<AtomicBool>>,
    live_rx: Option<Mutex<mpsc::Receiver<LivePtMsg>>>,
    live_preview_pixels: Option<(u32, u32, Vec<u8>)>,
    live_preview_tex: Option<egui::TextureHandle>,
    live_preview_dirty: bool,
    live_preview_spp: u32,
    live_preview_target: u32,
    live_preview_denoised: bool,
    cached_pt_scene: Option<(u64, Arc<PtScene>)>,
}

impl Default for StudioPathTraceJob {
    fn default() -> Self {
        Self {
            engine: RenderEngineKind::RealtimeTiled,
            spp_override: None,
            max_bounces: 6,
            fsm: RenderJobFsm::default(),
            active: None,
            spp_done: 0,
            target_spp: 64,
            started_at: 0.0,
            tonemap: ToneMapMode::AgX,
            post_stack_at_start: HdrPostStack::default(),
            safe_frame_at_start: None,
            rx: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            finish_early_flag: Arc::new(AtomicBool::new(false)),
            finalize_cancel: Arc::new(AtomicBool::new(false)),
            finalize_rx: None,
            preview_pixels: None,
            preview_tex: None,
            preview_dirty: false,
            backend_label: "Auto",
            live_pt_enabled: false,
            live_last_hash: 0,
            live_idle_secs: 0.0,
            live_active_hash: 0,
            live_cancel: None,
            live_rx: None,
            live_preview_pixels: None,
            live_preview_tex: None,
            live_preview_dirty: false,
            live_preview_spp: 0,
            live_preview_target: 16,
            live_preview_denoised: false,
            cached_pt_scene: None,
        }
    }
}

impl StudioPathTraceJob {
    fn stop_live_preview(&mut self) {
        if let Some(c) = self.live_cancel.take() {
            c.store(true, Ordering::Relaxed);
        }
        self.live_rx = None;
        self.live_active_hash = 0;
        self.live_preview_pixels = None;
        self.live_preview_tex = None;
        self.live_preview_dirty = false;
        self.live_preview_spp = 0;
        self.live_preview_denoised = false;
    }
    pub(crate) fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub(crate) fn effective_spp(&self, quality: RenderQuality) -> u32 {
        self.spp_override.unwrap_or(match quality {
            RenderQuality::Medium => 32,
            RenderQuality::High => 96,
            RenderQuality::Ultra => 256,
        })
    }

    pub(crate) fn request_finish_early(&self) {
        self.finish_early_flag.store(true, Ordering::Relaxed);
    }

    pub(crate) fn cancel(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        self.finalize_cancel.store(true, Ordering::Relaxed);
        self.active = None;
        self.rx = None;
        self.finalize_rx = None;
        self.preview_pixels = None;
        self.preview_tex = None;
        self.preview_dirty = false;
        self.fsm.cancel();
    }
}

#[inline]
fn intern_tex(
    handle: Option<&Handle<Image>>,
    tex_cache: &mut HashMap<AssetId<Image>, usize>,
    images: &Assets<Image>,
    textures: &mut Vec<Arc<image::RgbaImage>>,
) -> Option<usize> {
    let h = handle?;
    if let Some(&idx) = tex_cache.get(&h.id()) {
        return Some(idx);
    }
    let rgba = base_rgba(images, h)?;
    let idx = textures.len();
    textures.push(Arc::new(rgba));
    tex_cache.insert(h.id(), idx);
    Some(idx)
}

#[inline]
fn uv_parts_from_affine(xform: Affine2) -> ([f32; 4], [f32; 2]) {
    let m = xform.matrix2;
    let t = xform.translation;
    (
        [m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y],
        [t.x, t.y],
    )
}

fn append_mesh_triangles(
    mesh: &Mesh,
    gt: &GlobalTransform,
    mat_idx: usize,
    triangles: &mut Vec<PtTriangle>,
) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let norms = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => Some(n.as_slice()),
        _ => None,
    };
    let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(u)) => Some(u.as_slice()),
        _ => None,
    };
    enum Cols<'a> {
        F4(&'a [[f32; 4]]),
        F3(&'a [[f32; 3]]),
        None,
    }
    let cols = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
        Some(VertexAttributeValues::Float32x4(c)) => Cols::F4(c.as_slice()),
        Some(VertexAttributeValues::Float32x3(c)) => Cols::F3(c.as_slice()),
        _ => Cols::None,
    };

    let mat4 = gt.to_matrix();
    let mat3 = Mat3::from(gt.affine().matrix3);
    let det = mat3.determinant();
    let normal_mat = if det.abs() > 1e-8 {
        mat3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    let flip_winding = det < 0.0;

    let mut push_tri = |i0: usize, i1: usize, i2: usize| {
        let (i1, i2) = if flip_winding { (i2, i1) } else { (i1, i2) };
        if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() {
            return;
        }
        let v0 = mat4.transform_point3(Vec3::from_array(pos[i0]));
        let v1 = mat4.transform_point3(Vec3::from_array(pos[i1]));
        let v2 = mat4.transform_point3(Vec3::from_array(pos[i2]));
        let geo = (v1 - v0).cross(v2 - v0);
        if geo.length_squared() < 1e-12 {
            return;
        }
        let fallback_n = geo.normalize();
        let xform_n = |idx: usize| -> PtVec3 {
            let nv = norms
                .and_then(|ns| ns.get(idx))
                .map(|&n| (normal_mat * Vec3::from_array(n)).normalize_or_zero())
                .filter(|v| v.length_squared() > 0.5)
                .unwrap_or(fallback_n);
            to_pt3(nv)
        };
        let get_uv = |idx: usize| -> PtVec2 {
            let uv = uvs
                .and_then(|us| us.get(idx))
                .map(|&u| Vec2::from_array(u))
                .unwrap_or(Vec2::ZERO);
            to_pt2(uv)
        };
        let get_col = |idx: usize| -> PtVec3 {
            match cols {
                Cols::F4(cs) => cs
                    .get(idx)
                    .map(|c| PtVec3::new(c[0], c[1], c[2]))
                    .unwrap_or(PtVec3::ONE),
                Cols::F3(cs) => cs
                    .get(idx)
                    .map(|c| PtVec3::new(c[0], c[1], c[2]))
                    .unwrap_or(PtVec3::ONE),
                Cols::None => PtVec3::ONE,
            }
        };
        triangles.push(PtTriangle {
            v0: to_pt3(v0),
            v1: to_pt3(v1),
            v2: to_pt3(v2),
            n0: xform_n(i0),
            n1: xform_n(i1),
            n2: xform_n(i2),
            uv0: get_uv(i0),
            uv1: get_uv(i1),
            uv2: get_uv(i2),
            c0: get_col(i0),
            c1: get_col(i1),
            c2: get_col(i2),
            material: mat_idx,
        });
    };

    match mesh.indices() {
        Some(Indices::U16(indices)) => {
            for tri in indices.chunks_exact(3) {
                push_tri(tri[0] as usize, tri[1] as usize, tri[2] as usize);
            }
        }
        Some(Indices::U32(indices)) => {
            for tri in indices.chunks_exact(3) {
                push_tri(tri[0] as usize, tri[1] as usize, tri[2] as usize);
            }
        }
        None => {
            for base in (0..pos.len()).step_by(3) {
                if base + 2 < pos.len() {
                    push_tri(base, base + 1, base + 2);
                }
            }
        }
    }
}

fn pt_material_from_std(
    sm: Option<&StandardMaterial>,
    tex_cache: &mut HashMap<AssetId<Image>, usize>,
    images: &Assets<Image>,
    textures: &mut Vec<Arc<image::RgbaImage>>,
    base_ev_scale: f32,
) -> PtMaterial {
    let Some(m) = sm else {
        return PtMaterial::default();
    };
    let lin = m.base_color.to_linear();
    let (uv_mat, uv_offset) = uv_parts_from_affine(m.uv_transform);
    let alpha_mask = match m.alpha_mode {
        AlphaMode::Mask(c) => c,
        _ => 0.0,
    };
    PtMaterial {
        albedo: PtVec3::new(lin.red, lin.green, lin.blue),
        roughness: m.perceptual_roughness.clamp(0.005, 1.0),
        metallic: m.metallic.clamp(0.0, 1.0),
        specular: (m.reflectance / 0.16).clamp(0.0, 1.0),
        specular_tint: PtVec3::ONE,
        clearcoat: m.clearcoat,
        opacity: lin.alpha.clamp(0.0, 1.0),
        transmission: m.specular_transmission,
        ior: m.ior,
        alpha_mask,
        base_has_alpha: m.base_color_texture.is_some() && alpha_mask > 0.0,
        base_tex: intern_tex(m.base_color_texture.as_ref(), tex_cache, images, textures),
        normal_tex: intern_tex(m.normal_map_texture.as_ref(), tex_cache, images, textures),
        normal_scale: 1.0,
        normal_flip_y: m.flip_normal_map_y,
        metal_rough_tex: intern_tex(m.metallic_roughness_texture.as_ref(), tex_cache, images, textures),
        ao_tex: intern_tex(m.occlusion_texture.as_ref(), tex_cache, images, textures),
        ao_strength: 1.0,
        uv_mat,
        uv_offset,
        is_ground: false,
        emissive: m.emissive.luminance() > 0.01,
        emissive_color: {
            let em_lum = m.emissive.luminance();
            if em_lum > 1e-4 {
                PtVec3::new(m.emissive.red / em_lum, m.emissive.green / em_lum, m.emissive.blue / em_lum)
            } else {
                PtVec3::ZERO
            }
        },
        emissive_intensity: ((m.emissive.luminance() * base_ev_scale) / 0.65).min(50.0),
        emissive_fixture_visible: true,
        unlit: m.unlit,
        cull: arunika_core::CullMode::Both,
        edge_bevel_mm: 0.0,
        thin_walled: m.thickness < 0.005,
    }
}

#[derive(SystemParam)]
pub(crate) struct StudioSceneParams<'w, 's> {
    info: Res<'w, crate::arunika_ui::ModelInfo>,
    model_mats: Res<'w, ModelMaterials>,
    meshes: Res<'w, Assets<Mesh>>,
    images: Res<'w, Assets<Image>>,
    std_mats: Res<'w, Assets<StandardMaterial>>,
    main_cam_q: Query<
        'w,
        's,
        (
            &'static GlobalTransform,
            &'static Projection,
            Option<&'static DepthOfField>,
            Option<&'static DistanceFog>,
        ),
        (With<Camera3d>, With<MainCamera>),
    >,
    mesh_gt_q: Query<
        'w,
        's,
        (
            &'static GlobalTransform,
            Option<&'static Visibility>,
            Option<&'static InheritedVisibility>,
            Option<&'static crate::LayerName>,
        ),
        With<ModelMesh>,
    >,
    ground_q: Query<
        'w,
        's,
        (
            &'static Transform,
            &'static Mesh3d,
            &'static MeshMaterial3d<StandardMaterial>,
        ),
        With<Ground>,
    >,
}

fn extract_pt_scene(
    ui_state: &UiState,
    sun: &SunSettings,
    p: &StudioSceneParams,
    fog_comp: Option<&DistanceFog>,
) -> PtScene {
    let base_ev_scale = 1.0 / (1.2 * 2.0f32.powf(crate::BASE_EV100));
    let mut textures: Vec<Arc<image::RgbaImage>> = Vec::new();
    let mut tex_cache: HashMap<AssetId<Image>, usize> = HashMap::new();
    let mut materials: Vec<PtMaterial> = Vec::with_capacity(p.model_mats.0.len() + 4);
    let mut triangles: Vec<PtTriangle> = Vec::new();

    for (mat_idx, entry) in p.model_mats.0.iter().enumerate() {
        let base_tex_idx = intern_tex(entry.base_tex.as_ref(), &mut tex_cache, &p.images, &mut textures);
        let use_src_normal = entry.normal_src_tex.is_some();
        let normal_tex_idx = if entry.normal_on {
            intern_tex(
                entry.normal_src_tex.as_ref().or(entry.normal_tex.as_ref()),
                &mut tex_cache,
                &p.images,
                &mut textures,
            )
        } else {
            None
        };
        let metal_rough_tex_idx =
            intern_tex(entry.metal_rough_tex.as_ref(), &mut tex_cache, &p.images, &mut textures);
        let use_src_ao = entry.occlusion_src_tex.is_some();
        let ao_tex_idx = if entry.ao_on {
            intern_tex(
                entry.occlusion_src_tex.as_ref().or(entry.occlusion_tex.as_ref()),
                &mut tex_cache,
                &p.images,
                &mut textures,
            )
        } else {
            None
        };
        let effective_normal_scale = if use_src_normal {
            entry.normal.max(0.0)
        } else {
            1.0
        };
        let effective_ao_strength = if use_src_ao {
            entry.ao.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let (uv_mat, uv_offset) = if let Some(sm) = p.std_mats.get(&entry.handle) {
            uv_parts_from_affine(sm.uv_transform)
        } else {
            uv_parts_from_affine(Affine2::from_scale_angle_translation(
                Vec2::new(entry.uv_stretch[0], entry.uv_stretch[1]),
                entry.uv_rotate_deg.to_radians(),
                Vec2::new(entry.uv_offset[0], entry.uv_offset[1]),
            ))
        };
        let clay_mode = ui_state.display_mode == arunika_ui::DisplayMode::Light;
        let clay_albedo = srgb3_to_pt([0.68, 0.66, 0.63]);
        materials.push(if clay_mode && entry.opacity >= 0.99 && !entry.emissive {
            PtMaterial {
                albedo: clay_albedo,
                roughness: 0.92,
                metallic: 0.0,
                specular: 0.35,
                specular_tint: PtVec3::ZERO,
                clearcoat: 0.0,
                opacity: 1.0,
                transmission: 0.0,
                ior: 1.5,
                alpha_mask: entry.alpha_mask,
                base_has_alpha: false,
                base_tex: None,
                normal_tex: None,
                normal_scale: 0.0,
                normal_flip_y: false,
                metal_rough_tex: None,
                ao_tex: ao_tex_idx,
                ao_strength: effective_ao_strength,
                uv_mat,
                uv_offset,
                is_ground: false,
                emissive: false,
                emissive_color: PtVec3::ZERO,
                emissive_intensity: 0.0,
                emissive_fixture_visible: true,
                unlit: false,
                cull: entry.cull,
                edge_bevel_mm: entry.edge_bevel_mm.max(0.0),
                thin_walled: false,
            }
        } else {
            PtMaterial {
                albedo: srgb3_to_pt(entry.albedo),
                roughness: if metal_rough_tex_idx.is_some() { 1.0 } else { entry.roughness },
                metallic: if metal_rough_tex_idx.is_some() { 1.0 } else { entry.metallic },
                specular: entry.specular,
                specular_tint: srgb3_to_pt(entry.specular_tint),
                clearcoat: entry.clearcoat,
                opacity: entry.opacity,
                transmission: if ui_state.caustics {
                    entry.transmission
                } else {
                    0.0
                },
                ior: entry.ior,
                alpha_mask: entry.alpha_mask,
                base_has_alpha: entry.base_has_alpha,
                base_tex: base_tex_idx,
                normal_tex: normal_tex_idx,
                normal_scale: effective_normal_scale,
                normal_flip_y: entry.normal_flip_y,
                metal_rough_tex: metal_rough_tex_idx,
                ao_tex: ao_tex_idx,
                ao_strength: effective_ao_strength,
                uv_mat,
                uv_offset,
                is_ground: false,
                emissive: entry.emissive,
                emissive_color: srgb3_to_pt(entry.emissive_color),
                emissive_intensity: (entry.emissive_intensity
                    * crate::lights::EMISSIVE_UNIT_NITS
                    * base_ev_scale)
                    / 0.65,
                emissive_fixture_visible: entry.emissive_fixture_visible,
                unlit: entry.unlit,
                cull: entry.cull,
                edge_bevel_mm: entry.edge_bevel_mm.max(0.0),
                thin_walled: entry.thickness < 0.005,
            }
        });

        for part in &entry.parts {
            let Ok((gt, vis, ivis, layer_opt)) = p.mesh_gt_q.get(part.entity) else {
                continue;
            };
            let hidden_by_layer = layer_opt
                .map(|l| ui_state.hidden_layers.contains(&l.0))
                .unwrap_or(false);
            let hidden_by_fixture_only = entry.emissive && !entry.emissive_fixture_visible;
            let hidden_vis = matches!(vis, Some(Visibility::Hidden))
                || !ivis.map_or(true, |iv| iv.get());
            if hidden_vis && (!hidden_by_fixture_only || hidden_by_layer) {
                continue;
            }
            let Some(mesh) = p.meshes.get(&part.mesh) else {
                continue;
            };
            append_mesh_triangles(mesh, gt, mat_idx, &mut triangles);
        }
    }

    if let Ok((gt, ground_mesh_h, ground_mat_h)) = p.ground_q.single() {
        let g_mat_opt = p.std_mats.get(&ground_mat_h.0);
        let g_pt_mat = if let Some(gm) = g_mat_opt {
            let mut m = pt_material_from_std(Some(gm), &mut tex_cache, &p.images, &mut textures, base_ev_scale);
            m.is_ground = true;
            m
        } else {
            let base_lin = ground_base_color(ui_state.ground_kind, ui_state.ground_brightness)
                .to_linear();
            let tint = match ui_state.ground_kind {
                GroundKind::Grass => PtVec3::new(0.24, 0.42, 0.18),
                GroundKind::PlainWhite => PtVec3::new(0.92, 0.92, 0.90),
                GroundKind::Gravel => PtVec3::new(0.45, 0.42, 0.38),
                GroundKind::Grey => PtVec3::new(0.40, 0.40, 0.39),
                GroundKind::Water => PtVec3::new(0.08, 0.24, 0.34),
            };
            PtMaterial {
                albedo: PtVec3::new(
                    base_lin.red * tint.x,
                    base_lin.green * tint.y,
                    base_lin.blue * tint.z,
                ),
                roughness: if ui_state.ground_kind == GroundKind::Water {
                    0.015
                } else {
                    0.92
                },
                metallic: 0.0,
                clearcoat: if ui_state.ground_kind == GroundKind::Water {
                    0.65
                } else {
                    0.0
                },
                ior: if ui_state.ground_kind == GroundKind::Water {
                    1.33
                } else {
                    1.5
                },
                is_ground: true,
                ..Default::default()
            }
        };
        let g_mat_idx = materials.len();
        materials.push(g_pt_mat);
        let prev_len = triangles.len();
        if let Some(gm) = p.meshes.get(&ground_mesh_h.0) {
            let g_gt = GlobalTransform::from(*gt);
            append_mesh_triangles(gm, &g_gt, g_mat_idx, &mut triangles);
        }
        if triangles.len() == prev_len {
            let half = (gt.scale.x * 0.5).max(30.0);
            let cx = gt.translation.x;
            let cy = gt.translation.y;
            let cz = gt.translation.z;
            let a = PtVec3::new(cx - half, cy, cz - half);
            let b = PtVec3::new(cx + half, cy, cz - half);
            let c = PtVec3::new(cx + half, cy, cz + half);
            let d = PtVec3::new(cx - half, cy, cz + half);
            triangles.push(PtTriangle {
                v0: a,
                v1: c,
                v2: b,
                n0: PtVec3::Y,
                n1: PtVec3::Y,
                n2: PtVec3::Y,
                uv0: PtVec2::ZERO,
                uv1: PtVec2::ONE,
                uv2: PtVec2::X,
                c0: PtVec3::ONE,
                c1: PtVec3::ONE,
                c2: PtVec3::ONE,
                material: g_mat_idx,
            });
            triangles.push(PtTriangle {
                v0: a,
                v1: d,
                v2: c,
                n0: PtVec3::Y,
                n1: PtVec3::Y,
                n2: PtVec3::Y,
                uv0: PtVec2::ZERO,
                uv1: PtVec2::Y,
                uv2: PtVec2::ONE,
                c0: PtVec3::ONE,
                c1: PtVec3::ONE,
                c2: PtVec3::ONE,
                material: g_mat_idx,
            });
        }
    }

    let mut lights: Vec<PtLight> = Vec::new();
    for l in &ui_state.added_lights {
        let s = &l.state;
        if !s.on || s.intensity <= 0.0 {
            continue;
        }
        let dir = Vec3::from_array(s.direction).normalize_or_zero();
        let dir = if dir.length_squared() < 0.5 {
            Vec3::NEG_Y
        } else {
            dir
        };
        let rot = crate::lights::rotation_for_light(dir, s.right_axis.map(Vec3::from));
        let right = (rot * Vec3::X).normalize();
        let up = (rot * Vec3::Y).normalize();
        let lin_col = Color::srgb(s.color[0], s.color[1], s.color[2]).to_linear();
        let (inner_deg, outer_deg) =
            crate::lights::normalize_spot_angles(s.inner_angle_deg, s.outer_angle_deg);
        let kind = match s.kind {
            LightKind::Point => PtLightKind::Point,
            LightKind::Spot => PtLightKind::Spot,
            LightKind::Rect => PtLightKind::Rect,
            LightKind::Strip => PtLightKind::Strip,
            LightKind::Disc => PtLightKind::Disc,
        };
        let base_ev_scale = 1.0 / (1.2 * 2.0f32.powf(crate::BASE_EV100));
        lights.push(PtLight {
            kind,
            position: PtVec3::from_array(s.position),
            direction: to_pt3(dir),
            right: to_pt3(right),
            up: to_pt3(up),
            color: PtVec3::new(lin_col.red, lin_col.green, lin_col.blue),
            power: (s.intensity * crate::lights::LIGHT_OBJECT_RENDER_MULTIPLIER
                / (4.0 * std::f32::consts::PI))
                * base_ev_scale,
            range: s.range.max(0.5),
            width: s.size.max(0.05),
            height: if s.kind == LightKind::Strip {
                0.08
            } else {
                (s.size * 0.66).max(0.05)
            },
            radius: crate::lights::light_radius(s.size),
            inner_cos: inner_deg.to_radians().cos(),
            outer_cos: outer_deg.to_radians().cos(),
            cast_shadow: s.cast_shadow,
            light_only: s.light_only,
            ies_lut: s
                .ies_profile
                .as_deref()
                .and_then(crate::ies::resolve_ies_profile)
                .map(|p| p.lut),
        });
    }

    let base_ev_scale = 1.0 / (1.2 * 2.0f32.powf(crate::BASE_EV100));
    let sun_dir = to_pt3(sun.direction_with_north(ui_state.north_offset_deg));
    let sun_rgb = kelvin_to_rgb(sun.temperature_kelvin);
    let sun_lin = Color::srgb(sun_rgb[0], sun_rgb[1], sun_rgb[2]).to_linear();
    let sun_color = PtVec3::new(sun_lin.red, sun_lin.green, sun_lin.blue);
    let sun_eff_lux = if sun.elevation_deg > 0.0 { sun.intensity } else { 0.0 };
    let sun_strength = sun_eff_lux * base_ev_scale;
    let haze = if ui_state.cloud_on {
        ui_state.cloud_amount * 0.65
    } else {
        0.0
    };
    let boost = ui_state
        .auto_boost
        .clamp(0.0, (crate::MAX_AUTO_EXPOSURE_BRIGHTEN - ui_state.exposure_ev).max(0.0));
    let exposure_gain = 2.0f32.powf(ui_state.exposure_ev + boost);
    let sky_scale = crate::SKY_IBL_CD_M2 * base_ev_scale;
    let cloud_params = if ui_state.cloud_on {
        arunika_core::sky::CloudParams {
            kind: arunika_core::sky::CloudKind::from_str_name(&ui_state.cumulus_kind),
            amount: ui_state.cloud_amount,
            mid: ui_state.mid_clouds,
            cirrus: ui_state.cirrus,
            seed: ui_state.random_seed as u32,
        }
    } else {
        arunika_core::sky::CloudParams::default()
    };
    let sky_params = PtSkyParams {
        sun_dir,
        elevation_deg: sun.elevation_deg,
        temperature_kelvin: sun.temperature_kelvin,
        sun_intensity: sun.intensity,
        with_sun: true,
        haze,
        clouds: cloud_params,
    };

    let sky = match ui_state.sky_mode {
        SkyMode::Custom => {
            let sc = &ui_state.custom_sky_color;
            PtSkyMode::SolidColor(PtVec3::new(
                crate::render_engine::buffer::srgb_to_linear(sc[0]),
                crate::render_engine::buffer::srgb_to_linear(sc[1]),
                crate::render_engine::buffer::srgb_to_linear(sc[2]),
            ))
        }
        SkyMode::Hdri => {
            if let Some(path) = &ui_state.hdri_path {
                match crate::hdri::load_equirect(path) {
                    Ok(eq) => {
                        let scale = crate::hdri::hdri_sky_scale(&eq);
                        let data = eq
                            .data
                            .into_iter()
                            .map(|p| {
                                if eq.is_hdr {
                                    [
                                        (p[0].max(0.0) * scale).min(64.0),
                                        (p[1].max(0.0) * scale).min(64.0),
                                        (p[2].max(0.0) * scale).min(64.0),
                                    ]
                                } else {
                                    [
                                        crate::render_engine::buffer::srgb_to_linear(p[0]),
                                        crate::render_engine::buffer::srgb_to_linear(p[1]),
                                        crate::render_engine::buffer::srgb_to_linear(p[2]),
                                    ]
                                }
                            })
                            .collect();
                        PtSkyMode::Hdri {
                            width: eq.width,
                            height: eq.height,
                            data,
                        }
                    }
                    Err(_) => PtSkyMode::GeoSky(sky_params),
                }
            } else {
                PtSkyMode::GeoSky(sky_params)
            }
        }
        SkyMode::GeoSky => PtSkyMode::GeoSky(sky_params),
    };

    let horiz = PtVec3::new(-sun_dir.z, 0.03, sun_dir.x).normalize_or_zero();
    let fog_dir = if horiz.length_squared() > 0.1 { horiz } else { PtVec3::X };
    let fog_color = arunika_core::sky::sky_radiance_linear(
        fog_dir,
        &PtSkyParams { with_sun: false, ..sky_params },
    );

    let fog_density = (ui_state.fog_density * 0.35).max(0.0002);
    let _ = fog_comp;
    let section_plane = if ui_state.section_cut_enabled {
        Some(crate::section_cut::section_plane_vec4(
            ui_state.section_axis,
            ui_state.section_offset,
            ui_state.section_flip,
            p.info.bounds_min,
            p.info.bounds_max,
        ))
    } else {
        None
    };
    PtScene {
        triangles,
        materials,
        textures,
        lights,
        env: PtEnvironment {
            sky,
            env_intensity: ui_state.env_intensity.max(0.0),
            sky_scale,
            exposure_gain,
            transparent_bg: ui_state.transparent_bg,
            fog_enabled: ui_state.fog,
            fog_density,
            fog_height_falloff: 0.0,
            fog_base_height: 0.0,
            fog_mie_g: 0.55,
            fog_color,
            sun_dir: if sun_strength > 0.001 {
                Some(sun_dir)
            } else {
                None
            },
            sun_color,
            sun_strength,
            sun_angular_radius: {
                let low_sun = ((45.0 - sun.elevation_deg.clamp(2.0, 45.0)) / 43.0).clamp(0.0, 1.0);
                let base_clear = 0.008 + 0.006 * low_sun;
                let cloud_t = if ui_state.cloud_on {
                    ui_state.cloud_amount.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                base_clear + (0.12 - base_clear) * cloud_t.powf(1.3)
            },
            section_plane,
        },
        cache_key: 0,
    }
}

fn build_preview_rgba(width: u32, height: u32, linear: &[[f32; 4]], tm: ToneMapMode) -> (u32, u32, Vec<u8>) {
    let hdr = HdrImage {
        width,
        height,
        data: linear.to_vec(),
        albedo: None,
        normal: None,
    };
    let max_dim = width.max(height);
    let preview = if max_dim > 640 {
        let scale = 640.0 / max_dim as f32;
        let pw = ((width as f32 * scale).round() as u32).max(1);
        let ph = ((height as f32 * scale).round() as u32).max(1);
        hdr.resize_area(pw, ph)
    } else {
        hdr
    };
    let img = preview.to_rgba8_srgb(tm, 0.0);
    let (pw, ph) = img.dimensions();
    (pw, ph, img.into_raw())
}

fn extract_pt_camera(
    cam_gt: &GlobalTransform,
    cam_proj: &Projection,
    cam_dof: Option<&DepthOfField>,
    ui_state: &UiState,
    aspect: f32,
    sub_rect: Option<[f32; 4]>,
) -> PtCamera {
    let (vfov_rad, ortho_height) = match cam_proj {
        Projection::Perspective(p) => (p.fov, None),
        Projection::Orthographic(o) => {
            (60f32.to_radians(), Some(o.area.height().abs().max(0.5)))
        }
        Projection::Custom(c) => {
            if let Some(sp) = c.get::<crate::ShiftedPerspectiveProjection>() {
                (sp.base.fov, None)
            } else if ui_state.display_mode == arunika_ui::DisplayMode::Parallel {
                (60f32.to_radians(), Some(ui_state.fov_h_deg.max(1.0) * 0.4))
            } else {
                (60f32.to_radians(), None)
            }
        }
    };
    let vertical_shift = if ui_state.display_mode == arunika_ui::DisplayMode::TwoPoint {
        ui_state.vertical_shift.clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let focal_distance = cam_dof
        .map(|d| d.focal_distance)
        .unwrap_or(ui_state.dof_focal_distance)
        .max(0.1);
    let aperture_radius = if ui_state.dof_enabled && ortho_height.is_none() {
        let f_m = (ui_state.focal_mm / 1000.0).clamp(0.014, 0.25);
        let f_stops = cam_dof
            .map(|d| d.aperture_f_stops)
            .unwrap_or(ui_state.dof_aperture_f_stops)
            .max(0.5);
        (0.5 * f_m / f_stops).clamp(0.0, 0.25)
    } else {
        0.0
    };
    PtCamera {
        origin: to_pt3(cam_gt.translation()),
        forward: to_pt3(cam_gt.forward().as_vec3()),
        right: to_pt3(cam_gt.right().as_vec3()),
        up: to_pt3(cam_gt.up().as_vec3()),
        vfov_rad,
        aspect,
        ortho_height,
        sub_rect,
        aperture_radius,
        focal_distance,
        vertical_shift,
    }
}

fn live_static_scene_hash(
    ui_state: &UiState,
    sun: &SunSettings,
    p: &StudioSceneParams,
) -> u64 {
    let mut h = DefaultHasher::new();
    sun.azimuth_deg.to_bits().hash(&mut h);
    sun.elevation_deg.to_bits().hash(&mut h);
    sun.intensity.to_bits().hash(&mut h);
    sun.temperature_kelvin.to_bits().hash(&mut h);
    ui_state.exposure_ev.to_bits().hash(&mut h);
    ui_state.auto_boost.to_bits().hash(&mut h);
    ui_state.env_intensity.to_bits().hash(&mut h);
    ui_state.north_offset_deg.to_bits().hash(&mut h);
    (ui_state.display_mode as u8).hash(&mut h);
    (ui_state.sky_mode as u8).hash(&mut h);
    ui_state.hdri_path.hash(&mut h);
    ui_state.custom_sky_color.map(f32::to_bits).hash(&mut h);
    (ui_state.ground_kind as u8).hash(&mut h);
    ui_state.ground_brightness.to_bits().hash(&mut h);
    ui_state.cloud_on.hash(&mut h);
    ui_state.cloud_amount.to_bits().hash(&mut h);
    ui_state.cumulus_kind.hash(&mut h);
    ui_state.mid_clouds.to_bits().hash(&mut h);
    ui_state.cirrus.to_bits().hash(&mut h);
    ui_state.random_seed.hash(&mut h);
    ui_state.fog.hash(&mut h);
    ui_state.fog_density.to_bits().hash(&mut h);
    ui_state.caustics.hash(&mut h);
    ui_state.transparent_bg.hash(&mut h);
    ui_state.section_cut_enabled.hash(&mut h);
    ui_state.section_axis.hash(&mut h);
    ui_state.section_offset.to_bits().hash(&mut h);
    ui_state.section_flip.hash(&mut h);
    ui_state.hidden_layers.len().hash(&mut h);
    for l in &ui_state.hidden_layers {
        l.hash(&mut h);
    }
    ui_state.added_lights.len().hash(&mut h);
    for l in &ui_state.added_lights {
        l.state.on.hash(&mut h);
        l.state.intensity.to_bits().hash(&mut h);
        l.state.color.map(f32::to_bits).hash(&mut h);
        l.state.ies_profile.hash(&mut h);
        for v in l.state.position {
            v.to_bits().hash(&mut h);
        }
        for v in l.state.direction {
            v.to_bits().hash(&mut h);
        }
    }
    p.model_mats.0.len().hash(&mut h);
    for m in &p.model_mats.0 {
        m.roughness.to_bits().hash(&mut h);
        m.metallic.to_bits().hash(&mut h);
        m.transmission.to_bits().hash(&mut h);
        m.thickness.to_bits().hash(&mut h);
        m.opacity.to_bits().hash(&mut h);
        m.clearcoat.to_bits().hash(&mut h);
        m.specular.to_bits().hash(&mut h);
        m.ior.to_bits().hash(&mut h);
        m.emissive.hash(&mut h);
        m.emissive_intensity.to_bits().hash(&mut h);
        m.emissive_color.map(f32::to_bits).hash(&mut h);
        m.edge_bevel_mm.to_bits().hash(&mut h);
        m.triplanar_uv.hash(&mut h);
        m.normal.to_bits().hash(&mut h);
        m.ao.to_bits().hash(&mut h);
        m.normal_on.hash(&mut h);
        m.normal_flip_y.hash(&mut h);
        m.rough_on.hash(&mut h);
        m.metal_on.hash(&mut h);
        m.ao_on.hash(&mut h);
        m.uv_stretch.map(f32::to_bits).hash(&mut h);
        m.uv_rotate_deg.to_bits().hash(&mut h);
        m.uv_offset.map(f32::to_bits).hash(&mut h);
        m.base_tex.as_ref().map(|x| x.id()).hash(&mut h);
        m.normal_tex.as_ref().map(|x| x.id()).hash(&mut h);
        m.metal_rough_tex.as_ref().map(|x| x.id()).hash(&mut h);
        m.occlusion_tex.as_ref().map(|x| x.id()).hash(&mut h);
        for c in m.albedo {
            c.to_bits().hash(&mut h);
        }
        m.parts.len().hash(&mut h);
        for part in &m.parts {
            part.mesh.id().hash(&mut h);
            if let Ok((gt, vis, ivis, _)) = p.mesh_gt_q.get(part.entity) {
                matches!(vis, Some(Visibility::Hidden)).hash(&mut h);
                ivis.map_or(true, |iv| iv.get()).hash(&mut h);
                for f in gt.affine().to_cols_array() {
                    f.to_bits().hash(&mut h);
                }
            }
        }
    }
    h.finish()
}

fn live_camera_hash(cam_gt: &GlobalTransform, ui_state: &UiState) -> u64 {
    let mut h = DefaultHasher::new();
    for f in cam_gt.translation().to_array() {
        f.to_bits().hash(&mut h);
    }
    for f in cam_gt.forward().as_vec3().to_array() {
        f.to_bits().hash(&mut h);
    }
    ui_state.fov_h_deg.to_bits().hash(&mut h);
    ui_state.vertical_shift.to_bits().hash(&mut h);
    ui_state.dof_enabled.hash(&mut h);
    ui_state.dof_focal_distance.to_bits().hash(&mut h);
    ui_state.dof_aperture_f_stops.to_bits().hash(&mut h);
    ui_state.safe_viewport_rect.width().round().to_bits().hash(&mut h);
    ui_state.safe_viewport_rect.height().round().to_bits().hash(&mut h);
    h.finish()
}

fn get_or_extract_pt_scene(
    job: &mut StudioPathTraceJob,
    ui_state: &UiState,
    sun: &SunSettings,
    scene_params: &StudioSceneParams,
    cam_fog: Option<&DistanceFog>,
) -> Arc<PtScene> {
    let static_hash = live_static_scene_hash(ui_state, sun, scene_params);
    if let Some((cached_h, cached_arc)) = &job.cached_pt_scene {
        if *cached_h == static_hash {
            return cached_arc.clone();
        }
    }
    let mut pt_scene = extract_pt_scene(ui_state, sun, scene_params, cam_fog);
    pt_scene.cache_key = static_hash.max(1);
    let arc = Arc::new(pt_scene);
    job.cached_pt_scene = Some((static_hash, arc.clone()));
    arc
}

fn update_live_pt_preview(
    time: &Time,
    job: &mut StudioPathTraceJob,
    ui_state: &UiState,
    sun: &SunSettings,
    scene_params: &StudioSceneParams,
) {
    if !job.live_pt_enabled
        || job.engine != RenderEngineKind::StudioPathTrace
        || job.active.is_some()
        || ui_state.render_inflight
    {
        if job.live_rx.is_some() || job.live_preview_tex.is_some() {
            job.stop_live_preview();
        }
        if !job.live_pt_enabled {
            job.cached_pt_scene = None;
        }
        return;
    }

    // Drain any incoming live preview updates.
    let mut finished = false;
    let mut progress_msgs = Vec::new();
    if let Some(rx_mtx) = job.live_rx.as_ref() {
        if let Ok(rx) = rx_mtx.lock() {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    LivePtMsg::Progress {
                        hash,
                        spp_done,
                        target_spp,
                        width,
                        height,
                        rgba,
                        denoised,
                    } => {
                        if hash == job.live_active_hash {
                            progress_msgs.push((spp_done, target_spp, width, height, rgba, denoised));
                        }
                    }
                    LivePtMsg::Done => finished = true,
                }
            }
        }
    }
    for (spp_done, target_spp, width, height, rgba, denoised) in progress_msgs {
        job.live_preview_spp = spp_done;
        job.live_preview_target = target_spp;
        job.live_preview_denoised = denoised;
        job.live_preview_pixels = Some((width, height, rgba));
        job.live_preview_dirty = true;
    }
    if finished {
        job.live_rx = None;
        job.live_cancel = None;
    }

    let Ok((cam_gt, cam_proj, cam_dof, cam_fog)) = scene_params.main_cam_q.single() else {
        return;
    };
    let static_h = live_static_scene_hash(ui_state, sun, scene_params);
    let cam_h = live_camera_hash(cam_gt, ui_state);
    let h = static_h ^ cam_h.rotate_left(17);
    if h != job.live_last_hash {
        job.live_last_hash = h;
        job.live_idle_secs = 0.0;
        job.stop_live_preview();
        return;
    }

    job.live_idle_secs += time.delta_secs();
    if job.live_idle_secs < 0.45 || job.live_active_hash == h {
        return;
    }

    let vp = if ui_state.safe_viewport_rect.is_positive() {
        ui_state.safe_viewport_rect
    } else {
        ui_state.viewport_rect
    };
    if vp.width() < 160.0 || vp.height() < 120.0 {
        return;
    }
    let win_w = (ui_state.window_size[0] as f32).max(1.0);
    let win_h = (ui_state.window_size[1] as f32).max(1.0);
    let sub_rect = Some([
        (vp.left() / win_w).clamp(0.0, 0.99),
        (1.0 - vp.bottom() / win_h).clamp(0.0, 0.99),
        (vp.width() / win_w).clamp(0.01, 1.0),
        (vp.height() / win_h).clamp(0.01, 1.0),
    ]);
    let pt_cam = extract_pt_camera(
        cam_gt,
        cam_proj,
        cam_dof,
        ui_state,
        win_w / win_h,
        sub_rect,
    );
    let pt_scene = get_or_extract_pt_scene(job, ui_state, sun, scene_params, cam_fog);
    let pw = (vp.width() * 0.42).clamp(320.0, 640.0).round() as u32;
    let ph = ((pw as f32) * (vp.height() / vp.width())).max(180.0).round() as u32;
    let config = StudioRenderConfig {
        width: pw,
        height: ph,
        target_spp: 16,
        max_depth: 5,
        chunk_spp: 4,
        adaptive_sampling: true,
        adaptive_min_spp: 4,
        adaptive_noise_threshold: 0.03,
    };
    let tonemap = ToneMapMode::from_bevy(ui_state.tonemapping);
    let cancel = Arc::new(AtomicBool::new(false));
    let finish = Arc::new(AtomicBool::new(false));
    let cancel_w = cancel.clone();
    let (tx, rx) = mpsc::channel::<LivePtMsg>();

    job.live_cancel = Some(cancel);
    job.live_rx = Some(Mutex::new(rx));
    job.live_active_hash = h;
    job.live_preview_spp = 0;
    job.live_preview_target = config.target_spp;
    job.live_preview_denoised = false;

    std::thread::spawn(move || {
        let out = render_studio_progressive(
            &pt_scene,
            &pt_cam,
            &config,
            &cancel_w,
            &finish,
            |spp_done, target_spp, rgba_lin| {
                if cancel_w.load(Ordering::Relaxed) {
                    return;
                }
                let (bw, bh, bytes) =
                    build_preview_rgba(config.width, config.height, rgba_lin, tonemap);
                let _ = tx.send(LivePtMsg::Progress {
                    hash: h,
                    spp_done,
                    target_spp,
                    width: bw,
                    height: bh,
                    rgba: bytes,
                    denoised: false,
                });
            },
        );
        if let Some(res) = out {
            if !cancel_w.load(Ordering::Relaxed) {
                let mut hdr = HdrImage {
                    width: res.width,
                    height: res.height,
                    data: res.rgba_linear,
                    albedo: Some(res.albedo),
                    normal: Some(res.normal),
                };
                let denoised = hdr.denoise_hdr_in_place_quality(false).is_ok();
                let img = hdr.to_rgba8_srgb(tonemap, 0.0);
                let (dw, dh) = img.dimensions();
                let _ = tx.send(LivePtMsg::Progress {
                    hash: h,
                    spp_done: res.spp_done,
                    target_spp: config.target_spp,
                    width: dw,
                    height: dh,
                    rgba: img.into_raw(),
                    denoised,
                });
            }
        }
        let _ = tx.send(LivePtMsg::Done);
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_studio_pathtracer(
    time: Res<Time>,
    mut job: ResMut<StudioPathTraceJob>,
    mut ui_state: ResMut<UiState>,
    sun: Res<SunSettings>,
    scene_params: StudioSceneParams,
    mut latest_buf: Option<ResMut<LatestRenderBuffer>>,
    mut render_elems: Option<ResMut<crate::render_elements::RenderElementsState>>,
) {
    ui_state.studio_render_active = job.is_active();
    if job.active.is_none() {
        let wants_studio = job.engine == RenderEngineKind::StudioPathTrace
            && ui_state
                .clean_shot_requested
                .as_ref()
                .map_or(false, |r| !r.preview);
        if !wants_studio {
            update_live_pt_preview(&time, &mut job, &ui_state, &sun, &scene_params);
            return;
        }
        job.stop_live_preview();
        let Some(mut req) = ui_state.clean_shot_requested.take() else {
            return;
        };
        close_render_preview(&mut ui_state);

        let unique = arunika_ui::unique_output_path(&req.out);
        if unique != req.out {
            req.out = unique;
        }

        let Ok((cam_gt, cam_proj, cam_dof, cam_fog)) = scene_params.main_cam_q.single() else {
            mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
            notify(&mut ui_state, "Studio render failed: main camera missing");
            return;
        };

        let base_size = arunika_ui::render_output_base_size(&ui_state);
        let (aspect, sub_rect) = if let Some([u0, v0, u1, v1]) = ui_state.render_frame_norm {
            let win_aspect =
                ui_state.window_size[0] as f32 / ui_state.window_size[1].max(1) as f32;
            (win_aspect, Some([u0, 1.0 - v1, u1 - u0, v1 - v0]))
        } else {
            (base_size[0] as f32 / base_size[1].max(1) as f32, None)
        };
        let pt_cam = extract_pt_camera(cam_gt, cam_proj, cam_dof, &ui_state, aspect, sub_rect);

        let pt_scene = get_or_extract_pt_scene(&mut job, &ui_state, &sun, &scene_params, cam_fog);

        let target_spp = job.effective_spp(req.quality);
        let noise_thresh = match req.quality {
            arunika_ui::RenderQuality::Medium => 0.03,
            arunika_ui::RenderQuality::High => 0.015,
            arunika_ui::RenderQuality::Ultra => 0.008,
        };
        let config = StudioRenderConfig {
            width: base_size[0],
            height: base_size[1],
            target_spp,
            max_depth: job.max_bounces.clamp(2, 12),
            chunk_spp: 4,
            adaptive_sampling: true,
            adaptive_min_spp: 8,
            adaptive_noise_threshold: noise_thresh,
        };
        let tonemap = ToneMapMode::from_bevy(ui_state.tonemapping);
        let post_stack = HdrPostStack::from_ui(&ui_state);

        let cancel_flag = Arc::new(AtomicBool::new(false));
        let finish_early_flag = Arc::new(AtomicBool::new(false));
        let finalize_cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = cancel_flag.clone();
        let finish_worker = finish_early_flag.clone();
        let (tx, rx) = mpsc::channel::<StudioMsg>();

        std::thread::spawn(move || {
            let result = render_studio_progressive(
                &pt_scene,
                &pt_cam,
                &config,
                &cancel_worker,
                &finish_worker,
                |spp_done, target_spp, rgba_lin| {
                    let (pw, ph, preview_bytes) =
                        build_preview_rgba(config.width, config.height, rgba_lin, tonemap);
                    let _ = tx.send(StudioMsg::Progress {
                        spp_done,
                        target_spp,
                        width: pw,
                        height: ph,
                        rgba_srgb_preview: preview_bytes,
                    });
                },
            );
            match result {
                Some(output) => {
                    let _ = tx.send(StudioMsg::Finished(output));
                }
                None => {
                    let _ = tx.send(StudioMsg::Cancelled);
                }
            }
        });

        let out_parent = req.out.parent().unwrap_or(Path::new(".")).to_path_buf();
        let out_display = req.out.display().to_string();

        job.cancel_flag = cancel_flag;
        job.finish_early_flag = finish_early_flag;
        job.finalize_cancel = finalize_cancel;
        job.finalize_rx = None;
        job.rx = Some(Mutex::new(rx));
        job.spp_done = 0;
        job.target_spp = target_spp;
        job.started_at = time.elapsed_secs();
        job.tonemap = tonemap;
        job.post_stack_at_start = post_stack;
        job.safe_frame_at_start = ui_state.render_frame_norm;
        job.preview_pixels = None;
        job.preview_tex = None;
        job.preview_dirty = false;
        job.fsm.begin(RenderEngineKind::StudioPathTrace, time.elapsed_secs());
        job.active = Some(req);
        ui_state.studio_render_active = true;

        ui_state.render_phase = RenderJobPhase::Preparing;
        ui_state.render_job_fraction = 0.02;
        ui_state.screenshot_msg = Some(format!(
            "Studio Path Trace ({}x{}, 0/{target_spp} SPP)...",
            base_size[0], base_size[1]
        ));
        log_render_event(
            &ui_state.render_output_dir,
            &out_parent,
            "studio pathtrace start",
            &format!("{out_display} ({}x{}, {target_spp} SPP)", base_size[0], base_size[1]),
        );
        return;
    }

    // Poll non-blocking background finalize thread (OIDN AOVs + HDR Post + Dither + Write)
    if job.finalize_rx.is_some() {
        let outcome = job.finalize_rx.as_ref().and_then(|mtx| {
            mtx.lock().ok().and_then(|rx| match rx.try_recv() {
                Ok(res) => Some(res),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("studio finalize thread disconnected".to_string()))
                }
            })
        });
        let Some(res) = outcome else {
            return;
        };
        job.finalize_rx = None;
        let active_req = job.active.take();
        match res {
            Ok(fin) => {
                for w in fin.warnings {
                    bevy::log::warn!("Studio finalize warning: {w}");
                    notify(&mut ui_state, w);
                }
                let pt_size = [fin.hdr.width, fin.hdr.height];
                if let Some(buf) = latest_buf.as_mut() {
                    buf.store_with_meta(
                        fin.hdr,
                        fin.out.clone(),
                        RenderEngineKind::StudioPathTrace,
                        ToneMapMode::from_bevy(ui_state.tonemapping),
                        HdrPostStack::from_ui(&ui_state),
                    );
                }
                if let Some(re) = render_elems.as_mut() {
                    re.enqueue(fin.out.clone(), pt_size, fin.safe_frame_norm);
                }
                mark_queue_entry(&mut ui_state, fin.queue_entry, RenderMode::Image, "Done");
                if fin.queue_entry.is_some() {
                    ui_state.screenshot_inflight = Some(fin.out.clone());
                }
                let full_str = fin.out.display().to_string();
                let fname = fin
                    .out
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| full_str.clone());
                job.backend_label = fin.backend_used;
                ui_state.screenshot_msg = Some(format!(
                    "Studio render [{}] saved ({} SPP): {fname}",
                    fin.backend_used, fin.spp_done
                ));
                notify(
                    &mut ui_state,
                    format!(
                        "Studio render [{}] saved ({} SPP): {full_str}",
                        fin.backend_used, fin.spp_done
                    ),
                );
                log_render_event(
                    &ui_state.render_output_dir,
                    fin.out.parent().unwrap_or(Path::new(".")),
                    "studio pathtrace done",
                    &format!("{full_str} [{}] ({} SPP)", fin.backend_used, fin.spp_done),
                );
                if ui_state.render_preview_auto_show
                    && !fin.is_exr
                    && fin.queue_entry.is_none()
                {
                    ui_state.preview_tex = None;
                    ui_state.preview_path = Some(fin.out.clone());
                    ui_state.preview_open = true;
                    ui_state.preview_saved = true;
                }
                job.fsm.complete(fin.out);
                ui_state.render_job_fraction = 1.0;
                ui_state.render_phase = RenderJobPhase::Idle;
            }
            Err(e) => {
                if let Some(req) = active_req {
                    mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
                    log_render_event(
                        &ui_state.render_output_dir,
                        req.out.parent().unwrap_or(Path::new(".")),
                        "studio pathtrace failed",
                        &e,
                    );
                }
                notify(&mut ui_state, format!("Studio render failed: {e}"));
                job.fsm.fail(e);
                reset_render_progress(&mut ui_state);
            }
        }
        return;
    }

    let mut msgs = Vec::new();
    if let Some(rx_mtx) = job.rx.as_ref() {
        if let Ok(rx) = rx_mtx.lock() {
            while let Ok(m) = rx.try_recv() {
                msgs.push(m);
            }
        }
    }

    for msg in msgs {
        match msg {
            StudioMsg::Progress {
                spp_done,
                target_spp,
                width,
                height,
                rgba_srgb_preview,
            } => {
                job.spp_done = spp_done;
                job.target_spp = target_spp;
                job.fsm.set_rendering(0, 1, spp_done.saturating_sub(1), target_spp);
                job.preview_pixels = Some((width, height, rgba_srgb_preview));
                job.preview_dirty = true;
                ui_state.render_phase = RenderJobPhase::Capturing;
                ui_state.render_job_fraction =
                    (spp_done as f32 / target_spp.max(1) as f32) * 0.9;
                ui_state.screenshot_msg =
                    Some(format!("Studio Path Trace: {spp_done}/{target_spp} SPP..."));
            }
            StudioMsg::Cancelled => {
                if let Some(req) = job.active.take() {
                    mark_queue_entry(
                        &mut ui_state,
                        req.queue_entry,
                        RenderMode::Image,
                        "Cancelled",
                    );
                }
                job.rx = None;
                job.preview_pixels = None;
                job.preview_tex = None;
                job.preview_dirty = false;
                job.fsm.cancel();
                reset_render_progress(&mut ui_state);
                return;
            }
            StudioMsg::Finished(output) => {
                let Some(req) = job.active.clone() else {
                    return;
                };
                job.rx = None;
                job.preview_pixels = None;
                job.preview_tex = None;
                job.preview_dirty = false;

                let is_exr = req
                    .out
                    .extension()
                    .map_or(false, |e| e.eq_ignore_ascii_case("exr"));
                let do_denoise = effective_denoise_studio(&ui_state, req.quality) && !is_exr;
                let tonemap = job.tonemap;
                let post_stack = job.post_stack_at_start;
                let post = export_post_for_quality(&ui_state, req.quality);
                let safe_frame_norm = job.safe_frame_at_start;
                let watermark_owned = if ui_state.watermark_enabled
                    && !ui_state.watermark_text.trim().is_empty()
                {
                    Some((ui_state.watermark_text.clone(), ui_state.watermark_opacity))
                } else {
                    None
                };
                let cancel_flag = job.finalize_cancel.clone();
                let spp_done = output.spp_done;
                let backend_used = output.backend_used;
                job.backend_label = backend_used;
                let queue_entry = req.queue_entry;
                let out_path = req.out.clone();

                let mut hdr = HdrImage {
                    width: output.width,
                    height: output.height,
                    data: output.rgba_linear,
                    albedo: Some(output.albedo),
                    normal: Some(output.normal),
                };

                let (tx, rx) = mpsc::channel();
                job.fsm.enter_denoise();
                ui_state.render_phase = RenderJobPhase::Capturing;
                ui_state.render_job_fraction = 0.94;
                ui_state.screenshot_msg =
                    Some("Denoising (OIDN AOVs) & saving...".to_string());

                std::thread::spawn(move || {
                    if cancel_flag.load(Ordering::Relaxed) {
                        return;
                    }
                    let mut warnings = Vec::new();
                    if do_denoise {
                        if let Err(e) = hdr.denoise_hdr_in_place() {
                            warnings.push(format!("OIDN HDR denoise failed ({e}) - original kept"));
                        }
                    }
                    if cancel_flag.load(Ordering::Relaxed) {
                        return;
                    }
                    // Preserve pre-post, post-denoise linear HDR for non-destructive HDR Studio.
                    let cached_hdr = hdr.clone();
                    let save_res: Result<(), String> = (|| {
                        if let Some(parent) = out_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                std::fs::create_dir_all(parent).map_err(|e| {
                                    format!("failed to create output folder {}: {e}", parent.display())
                                })?;
                            }
                        }
                        if is_exr {
                            hdr.save_exr(&out_path)?;
                        } else {
                            hdr.apply_hdr_post_stack(&post_stack);
                            let mut rgba = hdr.to_rgba8_srgb(tonemap, 0.0);
                            let export_post = ExportPost {
                                grade: None,
                                ..post
                            };
                            if export_post.any() {
                                rgba = crate::post::apply_export_post_in_memory(rgba, &export_post);
                            }
                            if let Some((text, opacity)) = watermark_owned.as_ref() {
                                if let Err(e) = crate::post::stamp_text(&mut rgba, text, *opacity) {
                                    warnings.push(format!("Watermark failed ({e}) - original kept"));
                                }
                            }
                            crate::render_engine::dither_bayer_4x4(&mut rgba);
                            let tmp = out_path.with_extension("studio-tmp.png");
                            rgba.save(&tmp)
                                .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
                            std::fs::rename(&tmp, &out_path).map_err(|e| {
                                let _ = std::fs::remove_file(&tmp);
                                format!("failed to save to {}: {e}", out_path.display())
                            })?;
                        }
                        let meta = std::fs::metadata(&out_path).map_err(|e| {
                            format!(
                                "result file not found ({}): {e}",
                                out_path.display()
                            )
                        })?;
                        if meta.len() == 0 {
                            let _ = std::fs::remove_file(&out_path);
                            return Err(format!("empty result file (0 bytes): {}", out_path.display()));
                        }
                        Ok(())
                    })();
                    if !cancel_flag.load(Ordering::Relaxed) {
                        let _ = tx.send(save_res.map(|()| StudioFinalizeOk {
                            hdr: cached_hdr,
                            warnings,
                            spp_done,
                            backend_used,
                            is_exr,
                            out: out_path,
                            queue_entry,
                            safe_frame_norm,
                        }));
                    }
                });
                job.finalize_rx = Some(Mutex::new(rx));
                return;
            }
        }
    }
}

pub(crate) fn studio_ui_overlay(
    mut contexts: EguiContexts,
    mut job: ResMut<StudioPathTraceJob>,
    mut ui_state: ResMut<UiState>,
    time: Res<Time>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    let vp = if ui_state.safe_viewport_rect.is_positive() {
        ui_state.safe_viewport_rect
    } else {
        ui_state.viewport_rect
    };
    if vp.width() < 200.0 || vp.height() < 120.0 {
        return;
    }

    if job.live_preview_dirty {
        if let Some((pw, ph, bytes)) = job.live_preview_pixels.as_ref() {
            let color_img =
                egui::ColorImage::from_rgba_unmultiplied([*pw as usize, *ph as usize], bytes);
            job.live_preview_tex = Some(ctx.load_texture(
                "arunika-studio-viewport-live-preview",
                color_img,
                egui::TextureOptions::LINEAR,
            ));
        }
        job.live_preview_dirty = false;
    }

    if job.live_pt_enabled
        && job.engine == RenderEngineKind::StudioPathTrace
        && !job.is_active()
        && !ui_state.render_inflight
    {
        if let Some(tex) = job.live_preview_tex.as_ref() {
            egui::Area::new(egui::Id::new("arunika-live-pt-canvas"))
                .order(egui::Order::Background)
                .interactable(false)
                .fixed_pos(vp.min)
                .show(ctx, |ui| {
                    ui.set_min_size(vp.size());
                    ui.painter().image(
                        tex.id(),
                        vp,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                });
        }
        let badge_txt = if job.live_preview_spp == 0 {
            "Live PT: waiting camera settle...".to_string()
        } else if job.live_preview_denoised {
            format!(
                "Live PT · {}/{} SPP · OIDN",
                job.live_preview_spp, job.live_preview_target
            )
        } else {
            format!(
                "Live PT · {}/{} SPP",
                job.live_preview_spp, job.live_preview_target
            )
        };
        egui::Area::new(egui::Id::new("arunika-live-pt-badge"))
            .order(egui::Order::Middle)
            .fixed_pos(egui::pos2(vp.left() + 10.0, (vp.top() + 48.0).max(96.0)))
            .show(ctx, |ui| {
                crate::ui_theme::floating_hud_frame()
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(badge_txt)
                                .size(11.0)
                                .color(crate::ui_theme::pal().accent),
                        );
                    });
            });
    }

    if ui_state.render_mode_active && !job.is_active() && !ui_state.render_inflight {
        let vp_cx = vp.center().x - ctx.viewport_rect().center().x;
        // Sit strictly below the Camera / Display / Balanced bar (y ~ 56..90) so 1440x900 never overlaps!
        let bar_top = (vp.top() + 48.0).max(96.0);
        let compact = vp.width() < 780.0;
        egui::Area::new(egui::Id::new("arunika-dual-engine-switcher"))
            .order(egui::Order::Middle)
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(vp_cx, bar_top))
            .show(ctx, |ui| {
                crate::ui_theme::floating_hud_frame()
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            let rt_active = job.engine == RenderEngineKind::RealtimeTiled;
                            if crate::ui_theme::animated_tab_button(
                                ui,
                                "eng-rt",
                                if compact { "Tiled" } else { "Realtime (Tiled)" },
                                rt_active,
                                egui::vec2(if compact { 68.0 } else { 106.0 }, 24.0),
                            )
                            .clicked()
                            {
                                job.engine = RenderEngineKind::RealtimeTiled;
                            }

                            let st_active = job.engine == RenderEngineKind::StudioPathTrace;
                            if crate::ui_theme::animated_tab_button(
                                ui,
                                "eng-studio",
                                if compact { "Studio PT" } else { "Studio (Path Trace)" },
                                st_active,
                                egui::vec2(if compact { 82.0 } else { 124.0 }, 24.0),
                            )
                            .clicked()
                            {
                                job.engine = RenderEngineKind::StudioPathTrace;
                            }

                            if st_active {
                                ui.separator();
                                ui.label(
                                    egui::RichText::new("SPP")
                                        .size(11.0)
                                        .color(crate::ui_theme::pal().text_dim),
                                );
                                for (lbl, val) in [
                                    ("Auto", None),
                                    ("32", Some(32)),
                                    ("64", Some(64)),
                                    ("128", Some(128)),
                                    ("256", Some(256)),
                                ] {
                                    let sel = job.spp_override == val;
                                    if crate::ui_theme::animated_tab_button(
                                        ui,
                                        ("eng-spp", lbl),
                                        lbl,
                                        sel,
                                        egui::vec2(34.0, 22.0),
                                    )
                                    .clicked()
                                    {
                                        job.spp_override = val;
                                    }
                                }
                                ui.separator();
                                if crate::ui_theme::animated_tab_button(
                                    ui,
                                    "eng-live-pt",
                                    "Live PT",
                                    job.live_pt_enabled,
                                    egui::vec2(56.0, 22.0),
                                )
                                .on_hover_text("Progressive low-SPP Studio Path Trace preview when camera settles")
                                .clicked()
                                {
                                    job.live_pt_enabled = !job.live_pt_enabled;
                                    if !job.live_pt_enabled {
                                        job.stop_live_preview();
                                    }
                                }
                            }

                        });
                    });
            });
    }

    if job.is_active() {
        if job.preview_dirty {
            if let Some((pw, ph, bytes)) = job.preview_pixels.as_ref() {
                let color_img =
                    egui::ColorImage::from_rgba_unmultiplied([*pw as usize, *ph as usize], bytes);
                job.preview_tex = Some(ctx.load_texture(
                    "arunika-studio-live-preview",
                    color_img,
                    egui::TextureOptions::LINEAR,
                ));
            }
            job.preview_dirty = false;
        }

        // Compute a fixed size that always fits inside the viewport without
        // using `centered_and_justified` (the cause of the Area-height bug growing
        // each frame so the image slid down & pushed the Stop button out).
        let panel_w = (vp.width() * 0.72).clamp(360.0, 840.0).min((vp.width() - 24.0).max(260.0));
        let inner_w = (panel_w - 28.0).max(220.0);
        let max_panel_h = (vp.height() - 24.0).max(220.0);
        let chrome_h = 118.0;
        let img_box_h = (max_panel_h - chrome_h).clamp(120.0, 480.0);
        let panel_h = img_box_h + chrome_h;

        let top_left = egui::pos2(
            (vp.center().x - panel_w * 0.5).max(vp.left() + 8.0),
            (vp.center().y - panel_h * 0.5).max(vp.top() + 8.0),
        );
        let elapsed = (time.elapsed_secs() - job.started_at).max(0.0);
        let frac = (job.spp_done as f32 / job.target_spp.max(1) as f32).clamp(0.0, 1.0);
        let finishing = job.finish_early_flag.load(Ordering::Relaxed);

        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            job.cancel_flag.store(true, Ordering::Relaxed);
            ui_state.render_cancel_requested = true;
        }
        let screen = ctx.viewport_rect();
        egui::Area::new(egui::Id::new("arunika-studio-backdrop"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                ui.set_min_size(screen.size());
                let rect = ui.max_rect();
                ui.painter()
                    .rect_filled(rect, 0.0, egui::Color32::from_black_alpha(115));
                ui.interact(rect, ui.id().with("eater"), egui::Sense::click_and_drag());
            });
        let status_label = if job.spp_done == 0 {
            "Studio Path Trace - Live Preview".to_string()
        } else {
            format!("Studio Path Trace · {} - Live Preview", job.backend_label)
        };
        egui::Area::new(egui::Id::new("arunika-studio-live-canvas"))
            .order(egui::Order::Tooltip)
            .fixed_pos(top_left)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgba_unmultiplied(16, 16, 20, 248))
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(64, 64, 74)))
                    .corner_radius(egui::CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_width(inner_w);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&status_label)
                                    .strong()
                                    .size(13.0)
                                    .color(egui::Color32::from_rgb(244, 244, 245)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{}/{} SPP  ({:.1}s)",
                                            job.spp_done, job.target_spp, elapsed
                                        ))
                                        .size(12.0)
                                        .color(egui::Color32::from_rgb(0xAB, 0xD9, 0x68)),
                                    );
                                },
                            );
                        });
                        ui.add_space(8.0);

                        // Image box with FIXED dimensions (never stretches between frames)
                        let (box_rect, _) = ui.allocate_exact_size(
                            egui::vec2(inner_w, img_box_h),
                            egui::Sense::hover(),
                        );
                        ui.painter().rect_filled(
                            box_rect,
                            egui::CornerRadius::same(6),
                            egui::Color32::from_rgb(10, 10, 13),
                        );

                        if let Some(tex) = job.preview_tex.as_ref() {
                            let fitted = fit_rect_preserving_aspect(box_rect, tex.size_vec2());
                            ui.painter().image(
                                tex.id(),
                                fitted,
                                egui::Rect::from_min_max(
                                    egui::pos2(0.0, 0.0),
                                    egui::pos2(1.0, 1.0),
                                ),
                                egui::Color32::WHITE,
                            );
                        } else {
                            let spin_rect = egui::Rect::from_center_size(
                                box_rect.center() - egui::vec2(0.0, 14.0),
                                egui::vec2(24.0, 24.0),
                            );
                            ui.put(spin_rect, egui::Spinner::new().size(24.0));
                            ui.painter().text(
                                box_rect.center() + egui::vec2(0.0, 18.0),
                                egui::Align2::CENTER_CENTER,
                                "Building BVH and tracing first samples...",
                                egui::FontId::proportional(12.5),
                                egui::Color32::from_rgb(185, 185, 195),
                            );
                        }

                        ui.add_space(8.0);
                        ui.add(egui::ProgressBar::new(frac).show_percentage());
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            let can_save_now = job.spp_done >= 1 && !finishing;
                            let save_label = if finishing {
                                "Finishing & Saving..."
                            } else {
                                "Stop & Save Now"
                            };
                            let save_btn = egui::Button::new(
                                egui::RichText::new(save_label)
                                    .strong()
                                    .color(egui::Color32::from_rgb(16, 16, 18)),
                            )
                            .fill(if can_save_now {
                                egui::Color32::from_rgb(0xAB, 0xD9, 0x68)
                            } else {
                                egui::Color32::from_rgb(90, 90, 98)
                            })
                            .min_size(egui::vec2(130.0, 26.0));
                            if ui.add_enabled(can_save_now, save_btn).clicked() {
                                job.request_finish_early();
                            }

                            let stop_btn = egui::Button::new(
                                egui::RichText::new("Stop (Cancel)")
                                    .strong()
                                    .color(egui::Color32::from_rgb(255, 235, 235)),
                            )
                            .fill(egui::Color32::from_rgb(175, 48, 48))
                            .min_size(egui::vec2(105.0, 26.0));
                            if ui.add(stop_btn).clicked() {
                                job.cancel_flag.store(true, Ordering::Relaxed);
                                ui_state.render_cancel_requested = true;
                            }
                        });
                    });
            });
    }
}

/// Compute the centered sub-rect inside `bounds` while preserving the `img_size` aspect ratio.
fn fit_rect_preserving_aspect(bounds: egui::Rect, img_size: egui::Vec2) -> egui::Rect {
    if img_size.x <= 0.0 || img_size.y <= 0.0 || bounds.width() <= 0.0 || bounds.height() <= 0.0 {
        return bounds;
    }
    let scale = (bounds.width() / img_size.x).min(bounds.height() / img_size.y);
    let size = img_size * scale;
    egui::Rect::from_center_size(bounds.center(), size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_effective_spp_respects_override_and_quality_tiers() {
        let mut job = StudioPathTraceJob::default();
        assert_eq!(job.effective_spp(RenderQuality::Medium), 32);
        assert_eq!(job.effective_spp(RenderQuality::High), 96);
        assert_eq!(job.effective_spp(RenderQuality::Ultra), 256);
        job.spp_override = Some(256);
        assert_eq!(job.effective_spp(RenderQuality::Medium), 256);
    }

    #[test]
    fn studio_cancel_clears_active_state_and_sets_flag() {
        let mut job = StudioPathTraceJob::default();
        job.active = Some(CleanShotRequest {
            out: std::path::PathBuf::from("studio.png"),
            queue_entry: None,
            preview: false,
            quality: RenderQuality::High,
        });
        assert!(job.is_active());
        job.cancel();
        assert!(!job.is_active());
        assert!(job.cancel_flag.load(Ordering::Relaxed));
    }

    #[test]
    fn fit_rect_keeps_aspect_inside_bounds() {
        let bounds = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(400.0, 200.0));
        // A 16:9 image (640x360) inside a 2:1 box (400x200) -> full height 200, width ~355.5
        let fitted = fit_rect_preserving_aspect(bounds, egui::vec2(640.0, 360.0));
        assert!((fitted.height() - 200.0).abs() < 0.1);
        assert!((fitted.width() - (200.0 * 16.0 / 9.0)).abs() < 0.5);
        assert!((fitted.center() - bounds.center()).length() < 0.1);
    }
}