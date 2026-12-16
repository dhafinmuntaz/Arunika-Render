//! Backend 1 (Option C - Phase 2): Bevy Tiled Frustum Raster Engine.

use crate::arunika_ui::{
    self, notify, ModelInfo, RenderJobPhase, RenderMode, RenderQuality, ShadowQuality, UiState,
};
use crate::post::ExportPost;
use crate::render_engine::buffer::{HdrImage, HdrPostStack, ToneMapMode};
use crate::render_engine::fsm::{RenderEngineKind, RenderJobFsm};
use crate::render_engine::tiling::{
    tile_ndc_matrix, RenderTile, TileGrid, DEFAULT_TILE_CORE, DEFAULT_TILE_PADDING,
};
use crate::render_engine::LatestRenderBuffer;
use crate::{
    apply_render_effects, apply_vram_guard, close_render_preview,
    copy_main_camera_look, effective_denoise_raster, export_post_for_quality,
    jitter_offsets_for_passes, jitter_passes_for_quality, log_render_event, mark_queue_entry,
    reset_render_progress, ssr_settings_for_tier, taa_needs_reset, CleanShotRequest, Ground,
    MainCamera, PreParkPostLook, RenderSnapshot, VramGuard,
};
use bevy::anti_alias::smaa::Smaa;
use bevy::anti_alias::taa::TemporalAntiAliasing;
use bevy::asset::RenderAssetUsages;
use bevy::camera::{CameraProjection, Exposure, Hdr, RenderTarget, SubCameraView};
use bevy::core_pipeline::prepass::{DeferredPrepass, DepthPrepass, NormalPrepass};
use bevy::core_pipeline::tonemapping::DebandDither;
use bevy::image::Image;
use bevy::light::{ShadowFilteringMethod, Skybox};
use bevy::pbr::{
    ContactShadows, DistanceFog, ScreenSpaceAmbientOcclusion, ScreenSpaceReflections,
    ScreenSpaceTransmission,
};
use bevy::post_process::bloom::Bloom;
use bevy::post_process::dof::DepthOfField;
use bevy::post_process::effect_stack::{ChromaticAberration, LensDistortion, Vignette};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::view::window::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::render::view::{ColorGrading, Msaa, Tonemapping};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Component, Clone, Copy)]
pub(crate) struct TiledShotCamera;

impl bevy::render::sync_component::SyncComponent<bevy::render::RenderApp> for TiledShotCamera {
    type Target = Self;
}

impl bevy::render::extract_component::ExtractComponent<bevy::render::RenderApp>
    for TiledShotCamera
{
    type QueryData = &'static Self;
    type QueryFilter = With<Camera>;
    type Out = Self;

    fn extract_component(
        item: bevy::ecs::query::QueryItem<Self::QueryData>,
    ) -> Option<Self::Out> {
        Some(*item)
    }
}

#[derive(Resource, Debug, Clone, Default)]
pub(crate) struct TiledViewCounter {
    count: Arc<AtomicU64>,
}

impl TiledViewCounter {
    pub(crate) fn renders(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }
}

pub(crate) fn count_tiled_shot_renders(
    counter: Res<TiledViewCounter>,
    cameras: Query<&bevy::render::camera::ExtractedCamera, With<TiledShotCamera>>,
    pipeline_cache: Res<bevy::render::render_resource::PipelineCache>,
    mut settled: Local<bool>,
) {
    if cameras.is_empty() || pipeline_cache.waiting_pipelines().next().is_some() {
        *settled = false;
        return;
    }
    if !*settled {
        // Wait one extra frame after async pipeline compilation drains so tile 0 is fully shaded.
        *settled = true;
        return;
    }
    counter.count.fetch_add(1, Ordering::Relaxed);
}

fn counter_renders(counter: &Option<Res<TiledViewCounter>>) -> u64 {
    counter.as_ref().map(|c| c.renders()).unwrap_or(0)
}

/// Remap the Safe Frame sub-rect `[u0, v0, u1, v1]` (0..1, origin at the window's top-left)
/// exactly onto the full output NDC `[-1, +1] x [-1, +1]` so the export is 1:1 with the Safe Frame.
pub(crate) fn safe_frame_crop_ndc(norm: [f32; 4]) -> Mat4 {
    let [u0, v0, u1, v1] = norm;
    let du = (u1 - u0).max(1e-4);
    let dv = (v1 - v0).max(1e-4);
    let sx = 1.0 / du;
    let sy = 1.0 / dv;
    let tx = (1.0 - (u0 + u1)) / du;
    let ty = ((v0 + v1) - 1.0) / dv;
    Mat4::from_cols(
        Vec4::new(sx, 0.0, 0.0, 0.0),
        Vec4::new(0.0, sy, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(tx, ty, 0.0, 1.0),
    )
}

#[derive(Debug, Clone)]
struct TiledProjection {
    base: Projection,
    base_w: f32,
    base_h: f32,
    crop_ndc: Mat4,
    full_w: u32,
    full_h: u32,
    tile: RenderTile,
    jitter_px: Vec2,
}

impl CameraProjection for TiledProjection {
    fn get_clip_from_view(&self) -> Mat4 {
        tile_ndc_matrix(self.full_w, self.full_h, &self.tile, self.jitter_px)
            * self.crop_ndc
            * self.base.get_clip_from_view()
    }

    fn get_clip_from_view_for_sub(&self, sub_view: &SubCameraView) -> Mat4 {
        tile_ndc_matrix(self.full_w, self.full_h, &self.tile, self.jitter_px)
            * self.crop_ndc
            * self.base.get_clip_from_view_for_sub(sub_view)
    }

    fn update(&mut self, _width: f32, _height: f32) {
        self.base.update(self.base_w, self.base_h);
    }

    fn far(&self) -> f32 {
        self.base.far()
    }

    fn get_frustum_corners(&self, z_near: f32, z_far: f32) -> [Vec3A; 8] {
        self.base.get_frustum_corners(z_near, z_far)
    }
}

fn hdr_from_captured_image(img: &Image) -> Result<HdrImage, String> {
    let w = img.width();
    let h = img.height();
    let data = img
        .data
        .as_deref()
        .ok_or_else(|| "screenshot image has no CPU pixel buffer".to_string())?;
    match img.texture_descriptor.format {
        TextureFormat::Rgba16Float => HdrImage::from_rgba16f_bytes(w, h, data),
        TextureFormat::Rgba8UnormSrgb => {
            let buf = image::RgbaImage::from_raw(w, h, data.to_vec())
                .ok_or_else(|| "invalid Rgba8UnormSrgb screenshot buffer".to_string())?;
            Ok(HdrImage::from_rgba8_srgb(&buf))
        }
        _ => {
            let dyn_img = img
                .clone()
                .try_into_dynamic()
                .map_err(|e| format!("unsupported captured pixel format: {e:?}"))?;
            Ok(HdrImage::from_rgba8_srgb(&dyn_img.to_rgba8()))
        }
    }
}

#[derive(Resource, Default)]
pub(crate) struct TiledShotJob {
    fsm: RenderJobFsm,
    camera: Option<Entity>,
    image: Option<Handle<Image>>,
    null_target: Option<Handle<Image>>,
    target_size: [u32; 2],
    exr: bool,
    active: Option<CleanShotRequest>,
    grid: Option<TileGrid>,
    accum: Option<HdrImage>,
    snapshot: Option<RenderSnapshot>,
    prev_view: Option<crate::CameraSnapshot>,
    taa_attached: bool,
    transparent_bg: bool,
    vram_guard: Option<VramGuard>,
    total_passes: u32,
    pass: u32,
    tile_idx: usize,
    tile_aimed: bool,
    tile_spawned: bool,
    tile_warmup_target: u32,
    render_count_at_aim: u64,
    wait_since: f32,
    job_seq: u64,
    tile_capture_rx: Option<std::sync::Mutex<std::sync::mpsc::Receiver<Result<HdrImage, String>>>>,
    tonemap_at_start: ToneMapMode,
    post_stack_at_start: HdrPostStack,
    saved_ground_vis: Vec<(Entity, Visibility)>,
    use_taa: bool,
    has_rendered_once: bool,
    tile_retries: u32,
    safe_frame_norm: Option<[f32; 4]>,
    window_size_at_start: [u32; 2],
    save_size_at_start: [u32; 2],
    finalize_cancel: Arc<std::sync::atomic::AtomicBool>,
    finalize_rx: Option<
        std::sync::Mutex<std::sync::mpsc::Receiver<Result<(HdrImage, Vec<String>), String>>>,
    >,
    /// The last GPU pipeline combination proven to compile stably.
    last_warmed_key: Option<(RenderQuality, bool, ShadowQuality)>,
    /// True on the first render of the session or when the Quality/EXR/Shadow combination changes.
    cold_pipeline_job: bool,
    /// The `time.elapsed_secs()` value when the current tile was aimed (for real-time settling).
    tile_aim_time: f32,
    /// Previous capture of tile 0 for two-frame convergence verification
    /// (catching Bevy PBR shaders still compiling asynchronously on the first render of the batch!).
    tile_stability_prev: Option<HdrImage>,
}

impl TiledShotJob {
    pub(crate) fn is_active(&self) -> bool {
        self.active.is_some()
    }

    pub(crate) fn is_taa_active(&self) -> bool {
        self.active.is_some() && self.use_taa
    }

    pub(crate) fn needs_viewport_park(&self) -> bool {
        self.active.is_some() && self.vram_guard.is_some()
    }

    pub(crate) fn vram_guard_shadow(&self) -> Option<ShadowQuality> {
        self.vram_guard.map(|g| g.shadow)
    }

    /// Release ALL GPU resources of the render camera (despawn `TiledShotCamera`
    /// along with the G-buffer, DeferredPrepass, TAA history, SSR, SSAO, Bloom +
    /// remove the RenderTarget & null_target) so VRAM drops immediately once the render finishes!
    pub(crate) fn release_gpu_resources(
        &mut self,
        commands: &mut Commands,
        images: &mut Assets<Image>,
    ) {
        if let Some(cam) = self.camera.take() {
            if let Ok(mut e) = commands.get_entity(cam) {
                e.despawn();
            }
        }
        if let Some(h) = self.image.take() {
            images.remove(h.id());
        }
        if let Some(h) = self.null_target.take() {
            images.remove(h.id());
        }
        self.target_size = [0, 0];
        self.grid = None;
        self.snapshot = None;
        self.prev_view = None;
        self.vram_guard = None;
        self.tile_aimed = false;
        self.tile_spawned = false;
        self.tile_retries = 0;
        self.taa_attached = false;
        self.tile_stability_prev = None;
    }

    pub(crate) fn teardown(&mut self, commands: &mut Commands, images: &mut Assets<Image>) {
        self.tile_capture_rx = None;
        self.finalize_cancel.store(true, Ordering::Relaxed);
        self.finalize_rx = None;
        self.release_gpu_resources(commands, images);
        self.active = None;
        self.accum = None;
        self.fsm.cancel();
    }
}

pub(crate) fn finalize_and_save_hdr(
    mut hdr: HdrImage,
    save_size: [u32; 2],
    out: &Path,
    is_exr: bool,
    do_denoise: bool,
    tonemap: ToneMapMode,
    post_stack: &HdrPostStack,
    post: &ExportPost,
    watermark: Option<(&str, f32)>,
) -> Result<(HdrImage, Vec<String>), String> {
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create output folder {}: {e}", parent.display())
            })?;
        }
    }

    if hdr.width != save_size[0] || hdr.height != save_size[1] {
        hdr = hdr.resize_lanczos3(save_size[0], save_size[1]);
    }

    let mut warnings = Vec::new();
    let cached_hdr = if is_exr {
        hdr.save_exr(out)?;
        hdr
    } else {
        if do_denoise {
            if let Err(e) = hdr.denoise_hdr_in_place() {
                warnings.push(format!("Denoise failed ({e}) - original image kept"));
            }
        }
        // Snapshot linear post-denoise HDR BEFORE baked post-FX & watermark so HDR Studio stays non-destructive.
        let pre_post_hdr = hdr.clone();
        hdr.apply_hdr_post_stack(post_stack);

        let mut rgba = hdr.to_rgba8_srgb(tonemap, 0.0);
        let export_post = ExportPost {
            grade: None,
            ..*post
        };
        if export_post.any() {
            rgba = crate::post::apply_export_post_in_memory(rgba, &export_post);
        }
        if let Some((text, opacity)) = watermark {
            if !text.trim().is_empty() && opacity > 0.0 {
                if let Err(e) = crate::post::stamp_text(&mut rgba, text, opacity) {
                    warnings.push(format!("Watermark failed ({e}) - original image kept"));
                }
            }
        }
        crate::render_engine::dither_bayer_4x4(&mut rgba);

        let tmp = out.with_extension("arunika-tmp.png");
        rgba.save(&tmp)
            .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, out).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("failed to save to {}: {e}", out.display())
        })?;
        pre_post_hdr
    };

    let meta = std::fs::metadata(out).map_err(|e| {
        format!(
            "result file not found after saving ({}): {e}",
            out.display()
        )
    })?;
    if meta.len() == 0 {
        let _ = std::fs::remove_file(out);
        return Err(format!("empty result file (0 bytes): {}", out.display()));
    }

    Ok((cached_hdr, warnings))
}

#[inline]
fn hdr_compress(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let x = v.max(0.0);
    x / (1.0 + x)
}

/// Detect a uniform flat tile (the telltale sign of Bevy PBR shaders still compiling on the
/// first render of the session -> the GPU has only drawn a flat ClearColor with no mesh yet).
fn is_tile_uniform_flat(hdr: &HdrImage) -> bool {
    if hdr.width == 0 || hdr.height == 0 || hdr.data.is_empty() {
        return true;
    }
    let steps_x = 16u32.min(hdr.width);
    let steps_y = 16u32.min(hdr.height);
    let mut min_c = [f32::INFINITY; 3];
    let mut max_c = [f32::NEG_INFINITY; 3];
    for sy in 0..steps_y {
        let y = (sy * hdr.height / steps_y).min(hdr.height - 1);
        for sx in 0..steps_x {
            let x = (sx * hdr.width / steps_x).min(hdr.width - 1);
            let px = hdr.data[(y * hdr.width + x) as usize];
            for c in 0..3 {
                let v = hdr_compress(px[c]);
                min_c[c] = min_c[c].min(v);
                max_c[c] = max_c[c].max(v);
            }
        }
    }
    (max_c[0] - min_c[0]) < 0.008
        && (max_c[1] - min_c[1]) < 0.008
        && (max_c[2] - min_c[2]) < 0.008
}

/// Compare two tile captures (16x16 grid): true if both have already converged
/// (no new mesh/material/shadow has just finished compiling and popped in).
fn tiles_converged(a: &HdrImage, b: &HdrImage) -> bool {
    if a.width != b.width || a.height != b.height || a.data.is_empty() {
        return false;
    }
    let steps_x = 16u32.min(a.width);
    let steps_y = 16u32.min(a.height);
    let mut sum_diff = 0.0f32;
    let mut max_diff = 0.0f32;
    let mut count = 0u32;
    for sy in 0..steps_y {
        let y = (sy * a.height / steps_y).min(a.height - 1);
        for sx in 0..steps_x {
            let x = (sx * a.width / steps_x).min(a.width - 1);
            let idx = (y * a.width + x) as usize;
            let pa = a.data[idx];
            let pb = b.data[idx];
            let d = ((hdr_compress(pa[0]) - hdr_compress(pb[0])).abs()
                + (hdr_compress(pa[1]) - hdr_compress(pb[1])).abs()
                + (hdr_compress(pa[2]) - hdr_compress(pb[2])).abs())
                / 3.0;
            sum_diff += d;
            if d > max_diff {
                max_diff = d;
            }
            count += 1;
        }
    }
    if count == 0 {
        return true;
    }
    let mad = sum_diff / count as f32;
    mad < 0.015 && max_diff < 0.12
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_tiled_shot(
    mut commands: Commands,
    time: Res<Time>,
    mut job: ResMut<TiledShotJob>,
    mut images: ResMut<Assets<Image>>,
    mut ui_state: ResMut<UiState>,
    info: Res<ModelInfo>,
    main_cam_q: Query<
        (
            &GlobalTransform,
            &Projection,
            Option<&Skybox>,
            Option<&Exposure>,
            Option<&Tonemapping>,
            Option<&Bloom>,
            Option<&Smaa>,
            Option<&TemporalAntiAliasing>,
            Option<&ScreenSpaceReflections>,
            Option<&DistanceFog>,
            Option<&ScreenSpaceTransmission>,
            Option<&DepthOfField>,
            Option<&Vignette>,
            Option<&ChromaticAberration>,
            Option<&LensDistortion>,
        ),
        (With<Camera3d>, With<MainCamera>, Without<TiledShotCamera>),
    >,
    ssao_q: Query<Option<&ScreenSpaceAmbientOcclusion>, (With<Camera3d>, With<MainCamera>)>,
    mut tile_cam_q: Query<
        (
            &mut Transform,
            &mut Camera,
            &mut Projection,
            &mut RenderTarget,
        ),
        (With<TiledShotCamera>, Without<MainCamera>),
    >,
    counter: Option<Res<TiledViewCounter>>,
    pre_park: Option<Res<PreParkPostLook>>,
    mut latest_buf: Option<ResMut<LatestRenderBuffer>>,
    mut render_elems: Option<ResMut<crate::render_elements::RenderElementsState>>,
    mut ground_q: Query<(Entity, &mut Visibility), With<Ground>>,
) {
    if job.active.is_none() {
        job.vram_guard = None;
        for (e, prev_vis) in job.saved_ground_vis.drain(..) {
            if let Ok((_, mut vis)) = ground_q.get_mut(e) {
                *vis = prev_vis;
            }
        }
    }

    if job.active.is_none() {
        let wants_tiled = ui_state
            .clean_shot_requested
            .as_ref()
            .map_or(false, |r| !r.preview);
        if !wants_tiled {
            return;
        }
        let Some(mut req) = ui_state.clean_shot_requested.take() else {
            return;
        };

        close_render_preview(&mut ui_state);

        let unique = arunika_ui::unique_output_path(&req.out);
        if unique != req.out {
            req.out = unique;
        }

        let Ok((
            cam_gt,
            cam_proj,
            sky,
            exp,
            tm,
            bloom,
            smaa,
            taa,
            ssr,
            fog,
            transmission,
            dof,
            vignette,
            ca,
            distortion,
        )) = main_cam_q.single()
        else {
            mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
            notify(&mut ui_state, "Render failed: main camera missing");
            return;
        };
        let ssao = ssao_q.single().ok().flatten();

        let save_size = arunika_ui::render_output_base_size(&ui_state);
        let full_size = arunika_ui::render_internal_size(&ui_state, req.quality);
        let tile_core = if ui_state.low_vram {
            DEFAULT_TILE_CORE
        } else {
            match req.quality {
                RenderQuality::High => 2880,
                _ => 2560,
            }
        };
        let tile_pad = if ui_state.low_vram {
            DEFAULT_TILE_PADDING
        } else {
            match req.quality {
                RenderQuality::Medium => 128,
                RenderQuality::High => 192,
                RenderQuality::Ultra => 256,
            }
        };
        let grid = TileGrid::new(full_size[0], full_size[1], tile_core, tile_pad);
        let cap_size = grid.max_capture_size();

        let base_shadow = req.quality.render_shadow_quality();
        job.vram_guard =
            apply_vram_guard(&mut ui_state, &info, base_shadow, cap_size, req.quality.ssr_tier());

        let snap = RenderSnapshot::capture(
            cam_gt,
            cam_proj,
            sky,
            exp,
            dof,
            vignette,
            ca,
            distortion,
            pre_park.as_deref(),
            &ui_state,
            req.quality,
        );
        job.snapshot = Some(snap);

        let is_exr = req
            .out
            .extension()
            .map_or(false, |e| e.eq_ignore_ascii_case("exr"));

        if job.image.is_none() || job.target_size != cap_size || job.exr != is_exr {
            if let Some(old) = job.image.take() {
                images.remove(old.id());
            }
            let (format, bpp) = (TextureFormat::Rgba16Float, 8u32);
            let mut img = Image::new(
                Extent3d {
                    width: cap_size[0],
                    height: cap_size[1],
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                vec![0u8; (cap_size[0] * cap_size[1] * bpp) as usize],
                format,
                RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
            );
            img.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC
                | TextureUsages::RENDER_ATTACHMENT;
            job.image = Some(images.add(img));
            job.target_size = cap_size;
            job.exr = is_exr;
        }
        let tile_image = job.image.clone().expect("tile target image exists");

        if job.camera.is_none() {
            let cam = commands
                .spawn((
                    TiledShotCamera,
                    Camera3d::default(),
                    ShadowFilteringMethod::Temporal,
                    ContactShadows::default(),
                    Hdr,
                    DepthPrepass,
                    NormalPrepass,
                    DeferredPrepass,
                    Msaa::Off,
                    ColorGrading::default(),
                    Camera {
                        is_active: false,
                        ..default()
                    },
                    RenderTarget::from(tile_image.clone()),
                    Projection::Perspective(PerspectiveProjection {
                        fov: 1.0,
                        aspect_ratio: 1.0,
                        near: 0.1,
                        far: 2000.0,
                        ..Default::default()
                    }),
                    Transform::default(),
                ))
                .id();
            job.camera = Some(cam);
        }
        let Some(cam_e) = job.camera else {
            return;
        };

        commands
            .entity(cam_e)
            .insert(Transform::from_matrix(cam_gt.to_matrix()));

        let transparent_bg = ui_state.transparent_bg && !is_exr;
        job.saved_ground_vis.clear();
        if transparent_bg {
            for (e, mut vis) in &mut ground_q {
                job.saved_ground_vis.push((e, *vis));
                *vis = Visibility::Hidden;
            }
        }
        let tonemap_at_start = ToneMapMode::from_bevy(tm.copied().unwrap_or(Tonemapping::AgX));
        let post_stack_at_start = HdrPostStack::from_ui(&ui_state);
        copy_main_camera_look(
            &mut commands,
            cam_e,
            sky,
            exp,
            tm,
            bloom,
            smaa,
            taa,
            ssr,
            fog,
            transmission,
            dof,
            vignette,
            ca,
            distortion,
            ssao,
            transparent_bg,
        );

        let jitter_passes = jitter_passes_for_quality(req.quality, is_exr, false);
        let effective_ssr_tier = job
            .vram_guard
            .map(|g| g.ssr_tier)
            .unwrap_or(req.quality.ssr_tier());
        match effective_ssr_tier {
            Some(tier) => {
                commands.entity(cam_e).insert(ssr_settings_for_tier(tier));
            }
            None => {
                commands.entity(cam_e).remove::<ScreenSpaceReflections>();
            }
        }
        commands.entity(cam_e).remove::<Smaa>();

        let use_taa = jitter_passes == 0;
        if !use_taa {
            commands.entity(cam_e).remove::<TemporalAntiAliasing>();
            job.taa_attached = false;
        } else {
            let now = &job.snapshot.as_ref().expect("snapshot exists").camera;
            if taa_needs_reset(job.prev_view.as_ref(), now, job.taa_attached)
                || grid.tiles.len() > 1
            {
                commands.entity(cam_e).insert(TemporalAntiAliasing::default());
            }
            job.taa_attached = true;
        }
        job.prev_view = job.snapshot.as_ref().map(|s| s.camera.clone());
        job.use_taa = use_taa;

        apply_render_effects(&mut commands, cam_e, &ui_state, false, true, false);
        commands
            .entity(cam_e)
            .remove::<(Vignette, ChromaticAberration, LensDistortion, Bloom)>();
        commands.entity(cam_e).insert((
            Tonemapping::None,
            DebandDither::Disabled,
            ColorGrading::default(),
        ));

        let total_passes = jitter_passes.max(1);
        let tile_count = grid.tiles.len();
        let out_display = req.out.display().to_string();
        let out_parent = req.out.parent().unwrap_or(Path::new(".")).to_path_buf();

        job.job_seq = job.job_seq.wrapping_add(1);
        job.transparent_bg = transparent_bg;
        job.tonemap_at_start = tonemap_at_start;
        job.post_stack_at_start = post_stack_at_start;
        job.safe_frame_norm = ui_state.render_frame_norm;
        job.window_size_at_start = ui_state.window_size;
        job.save_size_at_start = save_size;
        job.finalize_cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        job.finalize_rx = None;
        job.accum = Some(HdrImage::new_zero(full_size[0], full_size[1]));
        job.grid = Some(grid);
        job.total_passes = total_passes;
        job.pass = 0;
        job.tile_idx = 0;
        job.tile_aimed = false;
        job.tile_spawned = false;
        job.tile_retries = 0;
        let eff_shadow = job
            .vram_guard
            .map(|g| g.shadow)
            .unwrap_or(base_shadow);
        let pipeline_key = (req.quality, is_exr, eff_shadow);
        let cold_start = !job.has_rendered_once || job.last_warmed_key != Some(pipeline_key);
        job.cold_pipeline_job = cold_start;
        job.tile_stability_prev = None;
        job.tile_aim_time = time.elapsed_secs();
        job.tile_warmup_target = if !use_taa {
            if cold_start { 4 } else { 2 }
        } else if cold_start {
            req.quality.effective_warmup_frames().max(16)
        } else {
            req.quality.effective_warmup_frames().max(8)
        };
        job.wait_since = time.elapsed_secs();
        job.tile_capture_rx = None;
        job.active = Some(req);
        job.fsm.begin(RenderEngineKind::RealtimeTiled, time.elapsed_secs());

        ui_state.render_phase = RenderJobPhase::Preparing;
        ui_state.render_job_fraction = 0.0;
        ui_state.screenshot_msg = Some(format!(
            "Rendering ({}x{}, {} tiles, {} passes)...",
            full_size[0], full_size[1], tile_count, total_passes
        ));
        log_render_event(
            &ui_state.render_output_dir,
            &out_parent,
            "tiled job start",
            &format!(
                "{out_display} ({}x{}, target {}x{}, {} tiles x {} passes)",
                full_size[0], full_size[1], cap_size[0], cap_size[1], tile_count, total_passes
            ),
        );
        return;
    }

    let Some(req) = job.active.clone() else {
        return;
    };

    // If the GPU stage is done and denoise/post/save is running on the background thread:
    // poll non-blocking so the UI stays at 60 FPS & the Stop button stays responsive!
    if job.finalize_rx.is_some() {
        let outcome = job.finalize_rx.as_ref().and_then(|mtx| {
            mtx.lock().ok().and_then(|rx| match rx.try_recv() {
                Ok(res) => Some(res),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("background finalize thread disconnected".to_string()))
                }
            })
        });
        let Some(res) = outcome else {
            return;
        };
        job.finalize_rx = None;
        match res {
            Ok((cached_hdr, warnings)) => {
                for w in warnings {
                    bevy::log::warn!("Finalize warning for {}: {w}", req.out.display());
                    notify(&mut ui_state, w);
                }
                let eff_shadow = req.quality.render_shadow_quality();
                job.last_warmed_key = Some((req.quality, job.exr, eff_shadow));
                job.has_rendered_once = true;
                let tiled_size = [cached_hdr.width, cached_hdr.height];
                if let Some(buf) = latest_buf.as_mut() {
                    buf.store_with_meta(
                        cached_hdr,
                        req.out.clone(),
                        RenderEngineKind::RealtimeTiled,
                        ToneMapMode::from_bevy(ui_state.tonemapping),
                        HdrPostStack::from_ui(&ui_state),
                    );
                }
                if let Some(re) = render_elems.as_mut() {
                    re.enqueue(req.out.clone(), tiled_size, job.safe_frame_norm);
                }
                mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Done");
                if req.queue_entry.is_some() {
                    ui_state.screenshot_inflight = Some(req.out.clone());
                }
                let full_str = req.out.display().to_string();
                let fname = req
                    .out
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| full_str.clone());
                ui_state.screenshot_msg = Some(format!("Render saved: {fname}"));
                notify(&mut ui_state, format!("Render saved: {full_str}"));
                log_render_event(
                    &ui_state.render_output_dir,
                    req.out.parent().unwrap_or(Path::new(".")),
                    "tiled job done",
                    &full_str,
                );
                if ui_state.render_preview_auto_show
                    && !job.exr
                    && req.queue_entry.is_none()
                {
                    ui_state.preview_tex = None;
                    ui_state.preview_path = Some(req.out.clone());
                    ui_state.preview_open = true;
                    ui_state.preview_saved = true;
                }
                job.fsm.complete(req.out);
                ui_state.render_job_fraction = 1.0;
                ui_state.render_phase = RenderJobPhase::Idle;
            }
            Err(e) => {
                mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
                notify(&mut ui_state, format!("Render failed: {e}"));
                log_render_event(
                    &ui_state.render_output_dir,
                    req.out.parent().unwrap_or(Path::new(".")),
                    "tiled job save failed",
                    &e,
                );
                job.fsm.fail(e);
                reset_render_progress(&mut ui_state);
            }
        }
        job.active = None;
        return;
    }

    let Some(cam_e) = job.camera else {
        mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
        notify(&mut ui_state, "Render failed: tiled camera missing");
        job.release_gpu_resources(&mut commands, &mut images);
        job.active = None;
        job.fsm.fail("tiled camera missing");
        reset_render_progress(&mut ui_state);
        return;
    };
    let Some(grid) = job.grid.clone() else {
        return;
    };
    let total_tiles = grid.tiles.len();
    let Some(tile) = grid.tiles.get(job.tile_idx).copied() else {
        return;
    };

    if !job.tile_spawned {
        let rendered_so_far = counter_renders(&counter).saturating_sub(job.render_count_at_aim);
        let watchdog_secs = if job.tile_aimed && rendered_so_far == 0 {
            60.0
        } else {
            15.0
        };
        if time.elapsed_secs() - job.wait_since > watchdog_secs {
            if let Ok((_, mut cam_c, _, _)) = tile_cam_q.get_mut(cam_e) {
                cam_c.is_active = false;
            }
            let reason = if !job.tile_aimed {
                "tiled camera did not aim in time"
            } else if ui_state.loading {
                "model was still loading"
            } else {
                "tile warmup timed out"
            };
            mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
            notify(&mut ui_state, format!("Render failed: {reason}"));
            log_render_event(
                &ui_state.render_output_dir,
                req.out.parent().unwrap_or(Path::new(".")),
                "tiled job failed",
                reason,
            );
            job.release_gpu_resources(&mut commands, &mut images);
            job.active = None;
            job.accum = None;
            job.grid = None;
            job.fsm.fail(reason);
            reset_render_progress(&mut ui_state);
            return;
        }

        if !job.tile_aimed {
            let Some(snap) = job.snapshot.clone() else {
                return;
            };
            let Ok((mut t, mut cam_c, mut proj, mut target)) = tile_cam_q.get_mut(cam_e) else {
                return;
            };

            let mut base_proj = snap.projection.clone();
            let (base_w, base_h, crop_ndc) = if let Some(norm) = job.safe_frame_norm {
                let ww = job.window_size_at_start[0].max(1) as f32;
                let wh = job.window_size_at_start[1].max(1) as f32;
                crate::set_projection_aspect(&mut base_proj, ww / wh);
                (ww, wh, safe_frame_crop_ndc(norm))
            } else {
                let fw = grid.full_w.max(1) as f32;
                let fh = grid.full_h.max(1) as f32;
                crate::set_projection_aspect(&mut base_proj, fw / fh);
                if let Projection::Orthographic(o) = &mut base_proj {
                    // Keep world vertical extent fixed regardless of 2K/4K/Ultra pixel height.
                    let h_world = o.area.height().abs().max(0.5);
                    o.scaling_mode = bevy::camera::ScalingMode::FixedVertical {
                        viewport_height: h_world,
                    };
                    o.scale = 1.0;
                }
                (fw, fh, Mat4::IDENTITY)
            };

            let jitter_px = if job.total_passes > 1 {
                let offsets = jitter_offsets_for_passes(job.total_passes);
                let (ox, oy) = offsets[(job.pass as usize) % offsets.len()];
                Vec2::new(ox, oy)
            } else {
                Vec2::ZERO
            };

            t.translation = snap.camera.translation;
            t.rotation = snap.camera.rotation;
            *target = RenderTarget::from(job.image.clone().expect("tile image exists"));
            cam_c.clear_color = if job.transparent_bg {
                bevy::camera::ClearColorConfig::Custom(Color::NONE)
            } else {
                bevy::camera::ClearColorConfig::Default
            };
            cam_c.is_active = true;
            *proj = Projection::custom(TiledProjection {
                base: base_proj,
                base_w,
                base_h,
                crop_ndc,
                full_w: grid.full_w,
                full_h: grid.full_h,
                tile,
                jitter_px,
            });

            if job.transparent_bg {
                commands.entity(cam_e).remove::<Skybox>();
            } else if let Some(sky) = &snap.sky {
                commands.entity(cam_e).insert(sky.clone());
            }
            if let Some(exp) = &snap.exposure {
                commands.entity(cam_e).insert(Exposure { ev100: exp.ev100 });
            }
            if let Some(d) = &snap.post.dof {
                commands.entity(cam_e).insert(*d);
            }
            if job.use_taa && total_tiles > 1 {
                commands
                    .entity(cam_e)
                    .insert(TemporalAntiAliasing::default());
            }

            job.tile_aimed = true;
            job.render_count_at_aim = counter_renders(&counter);
            job.wait_since = time.elapsed_secs();
            job.tile_aim_time = time.elapsed_secs();
            let (ti, p, tp) = (job.tile_idx as u32, job.pass, job.total_passes);
            job.fsm.set_rendering(ti, total_tiles as u32, p, tp);
        }

        if ui_state.loading {
            job.render_count_at_aim = counter_renders(&counter);
            return;
        }

        let rendered = counter_renders(&counter).saturating_sub(job.render_count_at_aim);
        let warmup = job.tile_warmup_target.max(1);
        let elapsed_since_aim = time.elapsed_secs() - job.tile_aim_time;
        let min_secs = if job.cold_pipeline_job && job.tile_idx == 0 && job.pass == 0 {
            if job.tile_stability_prev.is_some() { 0.25 } else { 0.55 }
        } else if job.cold_pipeline_job && job.pass == 0 {
            0.14
        } else {
            0.0
        };
        if rendered < warmup as u64 || elapsed_since_aim < min_secs {
            ui_state.render_phase = RenderJobPhase::WarmingUp;
            let unit_idx = (job.pass as usize * total_tiles + job.tile_idx) as f32;
            let total_units = (job.total_passes as usize * total_tiles).max(1) as f32;
            let sub = (rendered as f32 / warmup as f32).min(0.95);
            ui_state.render_job_fraction = ((unit_idx + sub * 0.5) / total_units) * 0.9;
            return;
        }

        let (tx, rx) = std::sync::mpsc::channel();
        commands
            .spawn(Screenshot::image(
                job.image.clone().expect("tile target image exists"),
            ))
            .observe(move |captured: On<ScreenshotCaptured>| {
                let _ = tx.send(hdr_from_captured_image(&captured.image));
            });
        job.tile_capture_rx = Some(std::sync::Mutex::new(rx));
        job.tile_spawned = true;
        job.wait_since = time.elapsed_secs();
        ui_state.render_phase = RenderJobPhase::Capturing;
        return;
    }

    enum TileCapPoll {
        Ready(HdrImage),
        Err(String),
        Pending,
    }
    let poll = job.tile_capture_rx.as_ref().map(|mtx| {
        mtx.lock().ok().map_or(TileCapPoll::Pending, |rx| match rx.try_recv() {
            Ok(Ok(hdr)) => TileCapPoll::Ready(hdr),
            Ok(Err(e)) => TileCapPoll::Err(e),
            Err(std::sync::mpsc::TryRecvError::Empty) => TileCapPoll::Pending,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                TileCapPoll::Err("tile screenshot observer disconnected".to_string())
            }
        })
    });
    let tile_hdr = match poll {
        None | Some(TileCapPoll::Pending) => {
            if time.elapsed_secs() - job.wait_since > 15.0 {
                job.tile_capture_rx = None;
                for (e, prev_vis) in job.saved_ground_vis.drain(..) {
                    if let Ok((_, mut vis)) = ground_q.get_mut(e) {
                        *vis = prev_vis;
                    }
                }
                if let Ok((_, mut cam_c, _, _)) = tile_cam_q.get_mut(cam_e) {
                    cam_c.is_active = false;
                }
                mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
                notify(
                    &mut ui_state,
                    format!(
                        "Render failed: tile {}/{} was not captured in time",
                        job.tile_idx + 1,
                        total_tiles
                    ),
                );
                log_render_event(
                    &ui_state.render_output_dir,
                    req.out.parent().unwrap_or(Path::new(".")),
                    "tiled job failed",
                    "tile screenshot timeout",
                );
                job.release_gpu_resources(&mut commands, &mut images);
                job.active = None;
                job.accum = None;
                job.grid = None;
                job.tile_aimed = false;
                job.tile_spawned = false;
                job.fsm.fail("tile screenshot timeout");
                reset_render_progress(&mut ui_state);
            }
            return;
        }
        Some(TileCapPoll::Err(e)) => {
            job.tile_capture_rx = None;
            for (e_ground, prev_vis) in job.saved_ground_vis.drain(..) {
                if let Ok((_, mut vis)) = ground_q.get_mut(e_ground) {
                    *vis = prev_vis;
                }
            }
            if let Ok((_, mut cam_c, _, _)) = tile_cam_q.get_mut(cam_e) {
                cam_c.is_active = false;
            }
            mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
            notify(&mut ui_state, format!("Render failed: {e}"));
            log_render_event(
                &ui_state.render_output_dir,
                req.out.parent().unwrap_or(Path::new(".")),
                "tiled job failed",
                &e,
            );
            job.release_gpu_resources(&mut commands, &mut images);
            job.active = None;
            job.accum = None;
            job.grid = None;
            job.tile_aimed = false;
            job.tile_spawned = false;
            job.fsm.fail(e);
            reset_render_progress(&mut ui_state);
            return;
        }
        Some(TileCapPoll::Ready(hdr)) => {
            job.tile_capture_rx = None;
            hdr
        }
    };

            // First-render safety net: if the tile is still flat and featureless
            // (mesh shaders not done compiling yet), wait for a few more GPU renders
            // then re-capture just this tile before accumulating.
            let max_flat_retries = if job.cold_pipeline_job {
                6
            } else if job.tile_idx == 0 && job.pass == 0 {
                2
            } else {
                1
            };
            let tile_is_flat = is_tile_uniform_flat(&tile_hdr);
            if !job.transparent_bg && tile_is_flat && job.tile_retries < max_flat_retries {
                job.tile_retries += 1;
                job.tile_spawned = false;
                job.tile_warmup_target = 10;
                job.render_count_at_aim = counter_renders(&counter);
                job.wait_since = time.elapsed_secs();
                job.tile_aim_time = time.elapsed_secs();
                ui_state.render_phase = RenderJobPhase::WarmingUp;
                return;
            }

            // Two-frame convergence check on Tile 0 while the pipeline is cold
            // (first render of the session / first batch after changing shadow/quality):
            // catching PBR shaders still compiling asynchronously even when the sky is already graded!
            if job.cold_pipeline_job && job.tile_idx == 0 && job.pass == 0 && job.tile_retries < 8 {
                match job.tile_stability_prev.take() {
                    None => {
                        job.tile_stability_prev = Some(tile_hdr);
                        job.tile_spawned = false;
                        job.tile_warmup_target = 8;
                        job.render_count_at_aim = counter_renders(&counter);
                        job.wait_since = time.elapsed_secs();
                        job.tile_aim_time = time.elapsed_secs();
                        ui_state.render_phase = RenderJobPhase::WarmingUp;
                        return;
                    }
                    Some(prev_hdr) => {
                        if !tiles_converged(&prev_hdr, &tile_hdr) {
                            job.tile_stability_prev = Some(tile_hdr);
                            job.tile_retries += 1;
                            job.tile_spawned = false;
                            job.tile_warmup_target = 8;
                            job.render_count_at_aim = counter_renders(&counter);
                            job.wait_since = time.elapsed_secs();
                            job.tile_aim_time = time.elapsed_secs();
                            ui_state.render_phase = RenderJobPhase::WarmingUp;
                            return;
                        }
                    }
                }
            }

            if !tile_is_flat {
                job.has_rendered_once = true;
            }
            job.tile_retries = 0;
            job.tile_stability_prev = None;

            if let Some(accum) = job.accum.as_mut() {
                accum.accumulate_tile_cropped(
                    tile.dst_x,
                    tile.dst_y,
                    &tile_hdr,
                    tile.crop_x,
                    tile.crop_y,
                    tile.dst_w,
                    tile.dst_h,
                );
            }

            let next_tile = job.tile_idx + 1;
            if next_tile < total_tiles {
                job.tile_idx = next_tile;
                job.tile_aimed = false;
                job.tile_spawned = false;
                job.tile_warmup_target = if job.use_taa {
                    req.quality.effective_warmup_frames().max(12)
                } else {
                    2
                };
                job.wait_since = time.elapsed_secs();
                let done_units = (job.pass as usize * total_tiles + job.tile_idx) as f32;
                let total_units = (job.total_passes as usize * total_tiles).max(1) as f32;
                ui_state.render_job_fraction = (done_units / total_units) * 0.9;
                return;
            }

            let next_pass = job.pass + 1;
            if next_pass < job.total_passes {
                job.pass = next_pass;
                job.tile_idx = 0;
                job.tile_aimed = false;
                job.tile_spawned = false;
                job.tile_warmup_target = if job.use_taa { 4 } else { 2 };
                job.wait_since = time.elapsed_secs();
                let done_units = (job.pass as usize * total_tiles) as f32;
                let total_units = (job.total_passes as usize * total_tiles).max(1) as f32;
                ui_state.render_job_fraction = (done_units / total_units) * 0.9;
                return;
            }

            // 1. Immediately release ALL GPU VRAM (despawn TiledShotCamera + target)
            //    and restore hidden cutout ground BEFORE the CPU denoise & encoding runs!
            for (e, prev_vis) in job.saved_ground_vis.drain(..) {
                if let Ok((_, mut vis)) = ground_q.get_mut(e) {
                    *vis = prev_vis;
                }
            }
            if let Ok((_, mut cam_c, _, _)) = tile_cam_q.get_mut(cam_e) {
                cam_c.is_active = false;
            }
            job.release_gpu_resources(&mut commands, &mut images);

            let Some(mut hdr) = job.accum.take() else {
                mark_queue_entry(&mut ui_state, req.queue_entry, RenderMode::Image, "Failed");
                notify(&mut ui_state, "Render failed: accumulation buffer missing");
                job.active = None;
                reset_render_progress(&mut ui_state);
                return;
            };
            hdr.scale_by_inv(job.total_passes);

            let save_size = if job.save_size_at_start[0] > 0 && job.save_size_at_start[1] > 0 {
                job.save_size_at_start
            } else {
                [hdr.width, hdr.height]
            };

            let do_denoise = effective_denoise_raster(&ui_state, req.quality);
            let tonemap = job.tonemap_at_start;
            let post_stack = job.post_stack_at_start;
            let post = export_post_for_quality(&ui_state, req.quality);
            let watermark_owned = if ui_state.watermark_enabled
                && !ui_state.watermark_text.trim().is_empty()
            {
                Some((ui_state.watermark_text.clone(), ui_state.watermark_opacity))
            } else {
                None
            };
            let out_path = req.out.clone();
            let is_exr = job.exr;
            let cancel_flag = job.finalize_cancel.clone();

            // 2. Run OIDN + HDR Post + Tonemap + Sharpen/Grain/Watermark/Dither + Save on a background thread
            //    so the UI stays at 60 FPS and the Stop button can be pressed at any time!
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                if cancel_flag.load(Ordering::Relaxed) {
                    return;
                }
                let wm_ref = watermark_owned.as_ref().map(|(t, o)| (t.as_str(), *o));
                let res = finalize_and_save_hdr(
                    hdr,
                    save_size,
                    &out_path,
                    is_exr,
                    do_denoise,
                    tonemap,
                    &post_stack,
                    &post,
                    wm_ref,
                );
                if !cancel_flag.load(Ordering::Relaxed) {
                    let _ = tx.send(res);
                }
            });
            job.finalize_rx = Some(std::sync::Mutex::new(rx));
            job.fsm.enter_write();
            ui_state.render_phase = RenderJobPhase::Capturing;
            ui_state.render_job_fraction = 0.94;
            ui_state.screenshot_msg = Some("Denoising & saving...".to_string());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn tiled_projection_keeps_full_aspect_on_square_tile_update() {
        let grid = TileGrid::new(3840, 2160, 1024, 64);
        let base = Projection::Perspective(PerspectiveProjection {
            fov: 60f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.05,
            far: 2000.0,
            ..Default::default()
        });
        let mut tp = TiledProjection {
            base,
            base_w: 3840.0,
            base_h: 2160.0,
            crop_ndc: Mat4::IDENTITY,
            full_w: 3840,
            full_h: 2160,
            tile: grid.tiles[0],
            jitter_px: Vec2::ZERO,
        };
        let before = tp.get_clip_from_view();
        tp.update(1152.0, 1152.0);
        let after = tp.get_clip_from_view();
        assert!(
            before.abs_diff_eq(after, 1e-5),
            "base projection aspect must not become 1:1 when the tile target is square"
        );
    }

    #[test]
    fn multi_tile_multi_pass_accumulates_and_saves_verified_png() {
        let grid = TileGrid::new(160, 160, 64, 8);
        assert!(grid.tiles.len() > 1, "must be multi-tile");
        let mut accum = HdrImage::new_zero(160, 160);
        for pass in 0..2u32 {
            let val = if pass == 0 { 0.25 } else { 0.75 };
            for tile in &grid.tiles {
                let mut t_img = HdrImage::new(tile.pad_w, tile.pad_h);
                for px in &mut t_img.data {
                    *px = [val, 0.5, 0.25, 1.0];
                }
                accum.accumulate_tile_cropped(
                    tile.dst_x,
                    tile.dst_y,
                    &t_img,
                    tile.crop_x,
                    tile.crop_y,
                    tile.dst_w,
                    tile.dst_h,
                );
            }
        }
        accum.scale_by_inv(2);
        for px in &accum.data {
            assert!((px[0] - 0.5).abs() < 1e-5, "got {:?}", px);
        }

        let dir = std::env::temp_dir().join(format!(
            "arunika-f2-subdir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.join("nested").join("render_tiled.png");
        let (cached, warnings) = finalize_and_save_hdr(
            accum,
            [160, 160],
            &out,
            false,
            false,
            ToneMapMode::AgX,
            &HdrPostStack::default(),
            &ExportPost::default(),
            None,
        )
        .expect("finalize_and_save_hdr must create the folder & save the file");
        assert!(warnings.is_empty());
        assert_eq!((cached.width, cached.height), (160, 160));
        assert!(out.exists(), "result file MUST exist on disk");
        assert!(std::fs::metadata(&out).unwrap().len() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiled_job_teardown_cleans_capture_rx_and_resets_state() {
        let mut app = App::new();
        app.insert_resource(Assets::<Image>::default());
        let (_tx, rx) = std::sync::mpsc::channel();

        let mut job = TiledShotJob::default();
        job.tile_capture_rx = Some(std::sync::Mutex::new(rx));
        job.active = Some(CleanShotRequest {
            out: PathBuf::from("out.png"),
            queue_entry: None,
            preview: false,
            quality: RenderQuality::High,
        });
        job.fsm.begin(RenderEngineKind::RealtimeTiled, 0.0);
        app.insert_resource(job);
        app.add_systems(
            Update,
            |mut commands: Commands,
             mut job: ResMut<TiledShotJob>,
             mut images: ResMut<Assets<Image>>| {
                job.teardown(&mut commands, &mut images);
            },
        );
        app.update();

        let job = app.world().resource::<TiledShotJob>();
        assert!(!job.is_active());
        assert!(job.tile_capture_rx.is_none(), "in-memory capture channel must be cleared on teardown");
    }

    #[test]
    fn uniform_flat_detector_catches_uncompiled_grey_tile() {
        let mut flat = HdrImage::new(64, 64);
        for px in &mut flat.data {
            *px = [0.44, 0.48, 0.54, 1.0];
        }
        assert!(is_tile_uniform_flat(&flat), "flat plain tile must be detected");

        let mut shaded = flat.clone();
        shaded.data[32 * 64 + 32] = [0.9, 0.2, 0.6, 1.0];
        assert!(!is_tile_uniform_flat(&shaded), "pictured tile must not be considered plain");
    }

    #[test]
    fn safe_frame_crop_ndc_maps_subrect_to_unit_ndc() {
        // Sub-rect 9:16 in a 1920x1080 window: u in [0.35, 0.65], v in [0.05, 0.85]
        let norm = [0.35, 0.05, 0.65, 0.85];
        let m = safe_frame_crop_ndc(norm);
        let ndc_x = |u: f32| 2.0 * u - 1.0;
        let ndc_y = |v: f32| 1.0 - 2.0 * v;
        let tl = m * Vec4::new(ndc_x(0.35), ndc_y(0.05), 0.0, 1.0);
        let br = m * Vec4::new(ndc_x(0.65), ndc_y(0.85), 0.0, 1.0);
        assert!((tl.x - (-1.0)).abs() < 1e-4, "left edge -> -1, got {}", tl.x);
        assert!((tl.y - 1.0).abs() < 1e-4, "top edge -> +1, got {}", tl.y);
        assert!((br.x - 1.0).abs() < 1e-4, "right edge -> +1, got {}", br.x);
        assert!((br.y - (-1.0)).abs() < 1e-4, "bottom edge -> -1, got {}", br.y);
    }

    #[test]
    fn tiled_job_release_gpu_resources_despawns_camera_and_images() {
        let mut app = App::new();
        let mut images = Assets::<Image>::default();
        let img_h = images.add(Image::default());
        let null_h = images.add(Image::default());
        app.insert_resource(images);
        let cam_e = app.world_mut().spawn((TiledShotCamera, Camera3d::default())).id();

        let mut job = TiledShotJob::default();
        job.camera = Some(cam_e);
        job.image = Some(img_h.clone());
        job.null_target = Some(null_h.clone());
        job.target_size = [1152, 1152];
        app.insert_resource(job);
        app.add_systems(
            Update,
            |mut commands: Commands,
             mut job: ResMut<TiledShotJob>,
             mut images: ResMut<Assets<Image>>| {
                job.release_gpu_resources(&mut commands, &mut images);
            },
        );
        app.update();

        let job = app.world().resource::<TiledShotJob>();
        assert!(job.camera.is_none(), "TiledShotCamera must be despawned after the render finishes");
        assert!(job.image.is_none(), "render target must be released");
        assert!(job.null_target.is_none(), "null target must be released");
        assert_eq!(job.target_size, [0, 0]);
        assert!(app.world().get_entity(cam_e).is_err(), "render camera entity must be fully removed from the world");
        let images = app.world().resource::<Assets<Image>>();
        assert!(images.get(&img_h).is_none(), "render target image asset must be removed");
        assert!(images.get(&null_h).is_none(), "null target asset must be removed");
    }

    #[test]
    fn tiles_converged_detects_compiling_mesh_pop_in() {
        let mut sky_only = HdrImage::new(64, 64);
        for y in 0..64 {
            let t = y as f32 / 63.0;
            for x in 0..64 {
                sky_only.data[(y * 64 + x) as usize] = [0.2 + 0.4 * t, 0.4 + 0.3 * t, 0.85, 1.0];
            }
        }
        // Sky gradient is NOT uniform flat (past bug fooled is_tile_uniform_flat),
        // yet identical sky_only vs sky_only converges, while sky_only vs rendered mesh does NOT!
        assert!(!is_tile_uniform_flat(&sky_only));
        assert!(tiles_converged(&sky_only, &sky_only));

        let mut with_mesh = sky_only.clone();
        for y in 20..56 {
            for x in 10..54 {
                with_mesh.data[(y * 64 + x) as usize] = [0.72, 0.32, 0.22, 1.0];
            }
        }
        assert!(
            !tiles_converged(&sky_only, &with_mesh),
            "mesh pop-in change must be detected as not yet converged"
        );
    }
}