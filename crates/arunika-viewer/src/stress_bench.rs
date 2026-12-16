//! Automated headless/offscreen full-app benchmark & stress suite.
//!
//! Invoked with `--stress-bench <output.json> [model.skp]`.
//! Drives all UI tabs, overlays, presets, environment/sun/cloud/ground sliders,
//! camera/DOF/post sliders, material inspector sliders/maps/Auto-PBR/templates/undo,
//! artificial lights, tools, section cut slider drag, Real-time Tiled & GPU Studio
//! Path Tracer renders, Live PT preview, and `.anka` save/load roundtrip while
//! recording per-step average & max single-frame latency (ms).

use crate::ai_director::AiDirectorState;
use crate::arunika_ui::{
    self, AspectRatio, AssetsTab, CompositionGrid, DisplayMode, GroundKind, LeftTab, ModelInfo,
    ModelMaterials, ModelPath, RenderModeTab, RenderQuality, RenderResolution, RightTab,
    ShadowQuality, SkyMode, TransformTool, UiState, ViewPreset, ViewportTool,
};
use crate::hdr_studio::HdrStudioState;
use crate::lights::{self, LightKind};
use crate::render_engine::fsm::RenderEngineKind;
use crate::render_engine::studio_pathtracer::StudioPathTraceJob;
use crate::render_engine::tiled_raster::TiledShotJob;
use crate::{project, CleanShotJob, CleanShotRequest, OrbitState, SunSettings};
use bevy::app::AppExit;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::view::Tonemapping;
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Serialize)]
pub struct BenchStepReport {
    pub name: String,
    pub frames: u32,
    pub total_ms: f64,
    pub avg_frame_ms: f64,
    pub max_frame_ms: f64,
    pub passed: bool,
    pub notes: String,
}

#[derive(Serialize)]
pub struct BenchReport {
    pub model: String,
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub steps: Vec<BenchStepReport>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    WaitModelLoad,
    IdleBaseline,
    UiAllTabsAndOverlays,
    ViewportPresetsAndDisplayModes,
    SunAzimuthElevationDrag,
    SunIntensityTempNorthDrag,
    DayDuskNightPresets,
    SkyModesAndCustomColor,
    CloudsAndWeatherDrag,
    GroundKindsAndBrightnessDrag,
    CameraOrbitFovDofDrag,
    ExposureAndPostEffectsDrag,
    MaterialInspectorSlidersAndMaps,
    MaterialAutoPbrAndTemplates,
    LightsSpawnEditMoveDelete,
    ToolsOutlinerLayersScenes,
    SectionCutSliderDrag,
    RealtimeTiledRender,
    StudioGpuPathtracerRender,
    LivePtPreviewAndOrbit,
    ProjectSaveLoadRoundtrip,
    Done,
}

#[derive(Resource)]
pub(crate) struct StressBenchState {
    pub out_path: Option<PathBuf>,
    work_dir: PathBuf,
    stage: Stage,
    sub_idx: u32,
    stage_frames: u32,
    stage_max_ms: f64,
    stage_sum_ms: f64,
    stage_started_at: Option<Instant>,
    last_tick_at: Option<Instant>,
    stage_notes: Vec<String>,
    reports: Vec<BenchStepReport>,
    bench_mat_idx: usize,
    bench_light_start_len: usize,
    shot_submitted: bool,
    shot_out: PathBuf,
}

impl Default for StressBenchState {
    fn default() -> Self {
        Self {
            out_path: None,
            work_dir: std::env::temp_dir().join("arunika-bench"),
            stage: Stage::WaitModelLoad,
            sub_idx: 0,
            stage_frames: 0,
            stage_max_ms: 0.0,
            stage_sum_ms: 0.0,
            stage_started_at: None,
            last_tick_at: None,
            stage_notes: Vec::new(),
            reports: Vec::new(),
            bench_mat_idx: 0,
            bench_light_start_len: 0,
            shot_submitted: false,
            shot_out: PathBuf::new(),
        }
    }
}

impl StressBenchState {
    pub(crate) fn with_output(out_path: Option<PathBuf>) -> Self {
        let work_dir = out_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("arunika-bench"));
        Self {
            out_path,
            work_dir,
            ..Default::default()
        }
    }
}

#[derive(SystemParam)]
pub(crate) struct BenchCtx<'w, 's> {
    commands: Commands<'w, 's>,
    ui: ResMut<'w, UiState>,
    sun: ResMut<'w, SunSettings>,
    orbit: ResMut<'w, OrbitState>,
    info: Res<'w, ModelInfo>,
    model_path: Res<'w, ModelPath>,
    model_mats: ResMut<'w, ModelMaterials>,
    meshes: ResMut<'w, Assets<Mesh>>,
    std_mats: ResMut<'w, Assets<StandardMaterial>>,
    ai_state: ResMut<'w, AiDirectorState>,
    hdr_studio: ResMut<'w, HdrStudioState>,
    shot_job: Res<'w, CleanShotJob>,
    tiled_job: Option<Res<'w, TiledShotJob>>,
    studio_job: ResMut<'w, StudioPathTraceJob>,
    exit: MessageWriter<'w, AppExit>,
    _marker: std::marker::PhantomData<&'s ()>,
}

fn finish_stage(
    st: &mut StressBenchState,
    next: Stage,
    name: &str,
    passed: bool,
    extra_note: Option<String>,
) {
    let total_ms = st
        .stage_started_at
        .map_or(st.stage_sum_ms, |t| t.elapsed().as_secs_f64() * 1000.0);
    let frames = st.stage_frames.max(1);
    let avg_frame_ms = st.stage_sum_ms / frames as f64;
    if let Some(n) = extra_note {
        st.stage_notes.push(n);
    }
    let notes = st.stage_notes.join("; ");
    eprintln!(
        "[STRESS_BENCH] {name:<34} | frames={frames:>4} | total={total_ms:>7.1}ms | avg={avg_frame_ms:>6.2}ms | max={:>7.2}ms | pass={passed} | {notes}",
        st.stage_max_ms
    );
    st.reports.push(BenchStepReport {
        name: name.to_string(),
        frames,
        total_ms,
        avg_frame_ms,
        max_frame_ms: st.stage_max_ms,
        passed,
        notes,
    });
    st.stage = next;
    st.sub_idx = 0;
    st.stage_frames = 0;
    st.stage_max_ms = 0.0;
    st.stage_sum_ms = 0.0;
    st.stage_started_at = Some(Instant::now());
    st.stage_notes.clear();
    st.shot_submitted = false;
}

fn write_report_and_exit(
    st: &mut StressBenchState,
    ctx: &mut BenchCtx,
    out_json: &std::path::Path,
) {
    let report = BenchReport {
        model: ctx.info.file.clone(),
        triangles: ctx.info.triangles,
        materials: ctx.info.materials,
        textures: ctx.info.textures,
        steps: std::mem::take(&mut st.reports),
    };
    if let Ok(json) = serde_json::to_string_pretty(&report) {
        if let Some(p) = out_json.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        let _ = std::fs::write(out_json, json);
        eprintln!("[STRESS_BENCH] Wrote JSON report: {}", out_json.display());
    }
    ctx.exit.write(AppExit::Success);
}

fn stage_label(s: Stage) -> &'static str {
    match s {
        Stage::WaitModelLoad => "01_model_load",
        Stage::IdleBaseline => "02_idle_baseline",
        Stage::UiAllTabsAndOverlays => "03_ui_all_tabs_overlays",
        Stage::ViewportPresetsAndDisplayModes => "04_viewport_presets_modes",
        Stage::SunAzimuthElevationDrag => "05_sun_az_el_drag",
        Stage::SunIntensityTempNorthDrag => "06_sun_int_temp_north_drag",
        Stage::DayDuskNightPresets => "07_day_night_presets",
        Stage::SkyModesAndCustomColor => "08_sky_modes_custom",
        Stage::CloudsAndWeatherDrag => "09_clouds_weather_drag",
        Stage::GroundKindsAndBrightnessDrag => "10_ground_kind_brightness",
        Stage::CameraOrbitFovDofDrag => "11_camera_orbit_fov_dof",
        Stage::ExposureAndPostEffectsDrag => "12_exposure_post_effects",
        Stage::MaterialInspectorSlidersAndMaps => "13_material_sliders_maps",
        Stage::MaterialAutoPbrAndTemplates => "14_material_autopbr_templates",
        Stage::LightsSpawnEditMoveDelete => "15_lights_spawn_edit_delete",
        Stage::ToolsOutlinerLayersScenes => "16_tools_layers_scenes",
        Stage::SectionCutSliderDrag => "17_section_cut_slider_drag",
        Stage::RealtimeTiledRender => "18_realtime_tiled_render",
        Stage::StudioGpuPathtracerRender => "19_studio_gpu_pt_render",
        Stage::LivePtPreviewAndOrbit => "20_live_pt_preview_orbit",
        Stage::ProjectSaveLoadRoundtrip => "21_project_save_load",
        Stage::Done => "done",
    }
}

fn next_after(s: Stage) -> Stage {
    match s {
        Stage::WaitModelLoad => Stage::Done,
        Stage::IdleBaseline => Stage::UiAllTabsAndOverlays,
        Stage::UiAllTabsAndOverlays => Stage::ViewportPresetsAndDisplayModes,
        Stage::ViewportPresetsAndDisplayModes => Stage::SunAzimuthElevationDrag,
        Stage::SunAzimuthElevationDrag => Stage::SunIntensityTempNorthDrag,
        Stage::SunIntensityTempNorthDrag => Stage::DayDuskNightPresets,
        Stage::DayDuskNightPresets => Stage::SkyModesAndCustomColor,
        Stage::SkyModesAndCustomColor => Stage::CloudsAndWeatherDrag,
        Stage::CloudsAndWeatherDrag => Stage::GroundKindsAndBrightnessDrag,
        Stage::GroundKindsAndBrightnessDrag => Stage::CameraOrbitFovDofDrag,
        Stage::CameraOrbitFovDofDrag => Stage::ExposureAndPostEffectsDrag,
        Stage::ExposureAndPostEffectsDrag => Stage::MaterialInspectorSlidersAndMaps,
        Stage::MaterialInspectorSlidersAndMaps => Stage::MaterialAutoPbrAndTemplates,
        Stage::MaterialAutoPbrAndTemplates => Stage::LightsSpawnEditMoveDelete,
        Stage::LightsSpawnEditMoveDelete => Stage::ToolsOutlinerLayersScenes,
        Stage::ToolsOutlinerLayersScenes => Stage::SectionCutSliderDrag,
        Stage::SectionCutSliderDrag => Stage::RealtimeTiledRender,
        Stage::RealtimeTiledRender => Stage::StudioGpuPathtracerRender,
        Stage::StudioGpuPathtracerRender => Stage::LivePtPreviewAndOrbit,
        Stage::LivePtPreviewAndOrbit => Stage::ProjectSaveLoadRoundtrip,
        Stage::ProjectSaveLoadRoundtrip | Stage::Done => Stage::Done,
    }
}

pub(crate) fn sync_stress_bench(
    mut st: ResMut<StressBenchState>,
    mut ctx: BenchCtx,
) {
    let Some(out_json) = st.out_path.clone() else {
        return;
    };
    if st.stage == Stage::Done {
        return;
    }

    let now = Instant::now();
    if st.stage_started_at.is_none() {
        let _ = std::fs::create_dir_all(&st.work_dir);
        st.stage_started_at = Some(now);
        st.last_tick_at = Some(now);
        return;
    }
    if let Some(prev) = st.last_tick_at {
        let dt_ms = prev.elapsed().as_secs_f64() * 1000.0;
        st.stage_sum_ms += dt_ms;
        if dt_ms > st.stage_max_ms {
            st.stage_max_ms = dt_ms;
        }
    }
    st.last_tick_at = Some(now);
    st.stage_frames += 1;
    if st.stage_frames == 1 {
        eprintln!("[STRESS_BENCH] >>> starting {}", stage_label(st.stage));
    }

    let max_stage_s = match st.stage {
        Stage::WaitModelLoad | Stage::RealtimeTiledRender => 60.0,
        Stage::StudioGpuPathtracerRender | Stage::LivePtPreviewAndOrbit => 120.0,
        _ => 45.0,
    };
    let elapsed_stage_s = st.stage_started_at.unwrap().elapsed().as_secs_f32();
    if elapsed_stage_s > max_stage_s {
        let lbl = stage_label(st.stage);
        let nxt = next_after(st.stage);
        let timed_out_sub = st.sub_idx;
        if st.stage == Stage::StudioGpuPathtracerRender {
            ctx.studio_job.cancel();
            ctx.studio_job.spp_override = None;
        }
        finish_stage(
            &mut st,
            nxt,
            lbl,
            false,
            Some(format!("watchdog timeout after {elapsed_stage_s:.1}s at sub={timed_out_sub}")),
        );
        if nxt == Stage::Done {
            write_report_and_exit(&mut st, &mut ctx, &out_json);
        }
        return;
    }

    match st.stage {
        Stage::WaitModelLoad => {
            let elapsed_s = st.stage_started_at.unwrap().elapsed().as_secs_f32();
            if !ctx.ui.loading && ctx.ui.loading_settle == 0 && ctx.info.triangles > 0 {
                // Pick first textured non-emissive material for PBR inspection bench
                st.bench_mat_idx = ctx
                    .model_mats
                    .0
                    .iter()
                    .position(|m| m.base_tex.is_some() && !m.emissive && !m.unlit)
                    .unwrap_or(0);
                // Fit orbit comfortably if no camera was saved
                let bmin = Vec3::from_array(ctx.info.bounds_min);
                let bmax = Vec3::from_array(ctx.info.bounds_max);
                let radius = ((bmax - bmin).length() * 0.5).max(2.0);
                if ctx.orbit.distance < 0.5 {
                    ctx.orbit.target = (bmin + bmax) * 0.5;
                    ctx.orbit.distance = radius * 1.4;
                }
                let idx = st.bench_mat_idx;
                finish_stage(
                    &mut st,
                    Stage::IdleBaseline,
                    "01_model_load",
                    true,
                    Some(format!(
                        "tris={}, mats={}, texs={}, bench_mat={}",
                        ctx.info.triangles, ctx.info.materials, ctx.info.textures, idx
                    )),
                );
            } else if elapsed_s > 60.0 {
                finish_stage(
                    &mut st,
                    Stage::Done,
                    "01_model_load",
                    false,
                    Some("timed out waiting for model load".to_string()),
                );
                write_report_and_exit(&mut st, &mut ctx, &out_json);
            }
        }

        Stage::IdleBaseline => {
            if st.stage_frames >= 20 {
                finish_stage(&mut st, Stage::UiAllTabsAndOverlays, "02_idle_baseline", true, None);
            }
        }

        Stage::UiAllTabsAndOverlays => {
            let k = st.sub_idx;
            match k {
                0 => { ctx.ui.left_visible = true; ctx.ui.left_tab = LeftTab::Outliner; }
                1 => { ctx.ui.left_tab = LeftTab::Materials; ctx.ui.selected = Some(st.bench_mat_idx); }
                2 => { ctx.ui.right_visible = true; ctx.ui.tab = RightTab::Environment; }
                3 => { ctx.ui.tab = RightTab::Inspector; }
                4 => { ctx.ui.tab = RightTab::Tour; }
                5 => { ctx.ui.tab = RightTab::Interaction; }
                6 => { ctx.ui.tab = RightTab::Template; }
                7 => { ctx.ui.library_open = true; ctx.ui.assets_tab = AssetsTab::Material; }
                8 => { ctx.ui.assets_tab = AssetsTab::Hdri; }
                9 => { ctx.ui.library_open = false; ctx.ui.control_guide_open = true; }
                10 => { ctx.ui.control_guide_open = false; ctx.ui.notifications_open = true; }
                11 => { ctx.ui.notifications_open = false; ctx.ui.about_open = true; }
                12 => { ctx.ui.about_open = false; ctx.ui.history_open = true; }
                13 => { ctx.ui.history_open = false; ctx.ai_state.panel_open = true; }
                14 => { ctx.ai_state.panel_open = false; ctx.hdr_studio.open = true; }
                15 => {
                    ctx.hdr_studio.open = false;
                    ctx.ui.render_mode_active = true;
                    ctx.ui.render_mode_tab = RenderModeTab::Photo;
                    ctx.ui.render_bar_visible = true;
                    ctx.ui.render_dock_expanded = true;
                }
                16 => { ctx.ui.render_mode_tab = RenderModeTab::Video; ctx.ui.save_render_open = true; }
                17 => {
                    ctx.ui.save_render_open = false;
                    ctx.ui.render_dock_expanded = false;
                    ctx.ui.render_bar_visible = false;
                    ctx.ui.render_mode_active = false;
                    ctx.ui.tab = RightTab::Environment;
                }
                _ => {
                    finish_stage(&mut st, Stage::ViewportPresetsAndDisplayModes, "03_ui_all_tabs_overlays", true, None);
                    return;
                }
            }
            st.sub_idx += 1;
        }

        Stage::ViewportPresetsAndDisplayModes => {
            let k = st.sub_idx;
            match k {
                0 => { ctx.ui.view_preset = ViewPreset::Draft; }
                1 => { ctx.ui.view_preset = ViewPreset::High; }
                2 => { ctx.ui.view_preset = ViewPreset::Balanced; }
                3 => { ctx.ui.display_mode = DisplayMode::TwoPoint; ctx.ui.vertical_shift = 0.08; }
                4 => { ctx.ui.display_mode = DisplayMode::Parallel; }
                5 => { ctx.ui.display_mode = DisplayMode::Light; }
                6 => { ctx.ui.display_mode = DisplayMode::Grid; }
                7 => { ctx.ui.display_mode = DisplayMode::Perspective; ctx.ui.vertical_shift = 0.0; }
                8 => { ctx.ui.comp_grid = CompositionGrid::RuleOfThirds; ctx.ui.aspect = AspectRatio::Ratio169; }
                9 => { ctx.ui.comp_grid = CompositionGrid::Off; ctx.ui.aspect = AspectRatio::Original; }
                10 => { ctx.ui.low_vram = true; }
                11 => { ctx.ui.low_vram = false; ctx.ui.vsync_enabled = false; }
                12 => { ctx.ui.vsync_enabled = true; }
                _ => {
                    finish_stage(&mut st, Stage::SunAzimuthElevationDrag, "04_viewport_presets_modes", true, None);
                    return;
                }
            }
            st.sub_idx += 1;
        }

        Stage::SunAzimuthElevationDrag => {
            let k = st.sub_idx;
            if k < 10 {
                ctx.sun.azimuth_deg = (k as f32) * 36.0;
            } else if k < 18 {
                ctx.sun.elevation_deg = 8.0 + ((k - 10) as f32) * 8.0;
            } else {
                finish_stage(&mut st, Stage::SunIntensityTempNorthDrag, "05_sun_az_el_drag", true, None);
                return;
            }
            st.sub_idx += 1;
        }

        Stage::SunIntensityTempNorthDrag => {
            let k = st.sub_idx;
            if k < 8 {
                ctx.sun.intensity = 10_000.0 + (k as f32) * 12_000.0;
            } else if k < 16 {
                ctx.sun.temperature_kelvin = 2500.0 + ((k - 8) as f32) * 550.0;
            } else if k < 24 {
                ctx.ui.north_offset_deg = ((k - 16) as f32) * 45.0;
            } else {
                ctx.ui.north_offset_deg = 0.0;
                finish_stage(&mut st, Stage::DayDuskNightPresets, "06_sun_int_temp_north_drag", true, None);
                return;
            }
            st.sub_idx += 1;
        }

        Stage::DayDuskNightPresets => {
            let k = st.sub_idx;
            match k {
                0 | 1 => { arunika_ui::apply_day_preset(&mut ctx.sun, &mut ctx.ui); }
                2 | 3 => { arunika_ui::apply_night_preset(&mut ctx.sun, &mut ctx.ui); }
                4 | 5 => { arunika_ui::apply_day_preset(&mut ctx.sun, &mut ctx.ui); }
                _ => {
                    finish_stage(&mut st, Stage::SkyModesAndCustomColor, "07_day_night_presets", true, None);
                    return;
                }
            }
            st.sub_idx += 1;
        }

        Stage::SkyModesAndCustomColor => {
            let k = st.sub_idx;
            match k {
                0 => { ctx.ui.sky_mode = SkyMode::Custom; ctx.ui.custom_sky_color = [0.7, 0.8, 0.95]; }
                2 => { ctx.ui.custom_sky_color = [0.95, 0.65, 0.45]; }
                4 => { ctx.ui.custom_sky_color = [0.25, 0.35, 0.55]; }
                6 => { ctx.ui.sky_mode = SkyMode::GeoSky; ctx.ui.env_intensity = 1.25; }
                8 => { ctx.ui.env_intensity = 1.0; }
                _ if k >= 10 => {
                    finish_stage(&mut st, Stage::CloudsAndWeatherDrag, "08_sky_modes_custom", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::CloudsAndWeatherDrag => {
            let k = st.sub_idx;
            match k {
                0 => { ctx.ui.cloud_on = true; ctx.ui.cumulus_kind = "Cumulus".into(); ctx.ui.cloud_amount = 0.3; }
                2 => { ctx.ui.cumulus_kind = "Stratus".into(); ctx.ui.cloud_amount = 0.5; }
                4 => { ctx.ui.cumulus_kind = "Cirrus".into(); ctx.ui.cirrus = 0.6; }
                6 => { ctx.ui.cumulus_kind = "Nimbus".into(); ctx.ui.mid_clouds = 0.7; ctx.ui.random_seed += 1; }
                8 => { ctx.ui.fog = true; ctx.ui.fog_density = 0.015; }
                10 => { ctx.ui.fog_density = 0.004; }
                12 => { ctx.ui.fog = false; ctx.ui.cloud_on = false; }
                _ if k >= 14 => {
                    finish_stage(&mut st, Stage::GroundKindsAndBrightnessDrag, "09_clouds_weather_drag", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::GroundKindsAndBrightnessDrag => {
            let k = st.sub_idx;
            match k {
                0 => { ctx.ui.ground_kind = GroundKind::Grass; }
                2 => { ctx.ui.ground_kind = GroundKind::Gravel; }
                4 => { ctx.ui.ground_kind = GroundKind::Grey; }
                6 => { ctx.ui.ground_kind = GroundKind::Water; }
                8..=15 => { ctx.ui.ground_brightness = 0.5 + ((k - 8) as f32) * 0.2; }
                16 => { ctx.ui.ground_kind = GroundKind::PlainWhite; ctx.ui.ground_brightness = 1.0; }
                _ if k >= 18 => {
                    finish_stage(&mut st, Stage::CameraOrbitFovDofDrag, "10_ground_kind_brightness", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::CameraOrbitFovDofDrag => {
            let k = st.sub_idx;
            if k < 8 {
                ctx.orbit.yaw += 0.2;
                ctx.orbit.pitch = (ctx.orbit.pitch + 0.03).clamp(-0.6, 0.8);
                ctx.ui.fov_h_deg = 45.0 + (k as f32) * 4.0;
            } else if k < 14 {
                ctx.ui.dof_enabled = true;
                ctx.ui.dof_focal_distance = 3.0 + ((k - 8) as f32) * 2.5;
                ctx.ui.dof_aperture_f_stops = 2.0 + ((k - 8) as f32) * 1.2;
            } else {
                ctx.ui.dof_enabled = false;
                ctx.ui.fov_h_deg = 55.0;
                finish_stage(&mut st, Stage::ExposureAndPostEffectsDrag, "11_camera_orbit_fov_dof", true, None);
                return;
            }
            st.sub_idx += 1;
        }

        Stage::ExposureAndPostEffectsDrag => {
            let k = st.sub_idx;
            match k {
                0..=5 => {
                    ctx.ui.auto_exposure = false;
                    ctx.ui.exposure_ev = -1.0 + (k as f32) * 0.4;
                    ctx.ui.bloom_intensity = (k as f32) * 0.06;
                    ctx.ui.shadow_brightness = 0.5 + (k as f32) * 0.3;
                }
                6 => {
                    ctx.ui.auto_exposure = true;
                    ctx.ui.exposure_ev = 0.0;
                    ctx.ui.shadow_quality = ShadowQuality::Off;
                }
                7 => { ctx.ui.shadow_quality = ShadowQuality::Draft; ctx.ui.soft_shadows = false; }
                8 => { ctx.ui.shadow_quality = ShadowQuality::On; ctx.ui.soft_shadows = true; }
                9 => {
                    ctx.ui.ssao_enabled = true;
                    ctx.ui.grade_enabled = true;
                    ctx.ui.grade_saturation = 1.12;
                    ctx.ui.grade_contrast = 1.08;
                    ctx.ui.vignette_enabled = true;
                    ctx.ui.vignette_intensity = 0.25;
                    ctx.ui.ca_enabled = true;
                    ctx.ui.tonemapping = Tonemapping::ReinhardLuminance;
                }
                10 => {
                    ctx.ui.tonemapping = Tonemapping::AgX;
                    ctx.ui.agx_punchy = true;
                    ctx.ui.vignette_enabled = false;
                    ctx.ui.ca_enabled = false;
                    ctx.ui.grade_enabled = false;
                }
                _ => {
                    finish_stage(&mut st, Stage::MaterialInspectorSlidersAndMaps, "12_exposure_post_effects", true, None);
                    return;
                }
            }
            st.sub_idx += 1;
        }

        Stage::MaterialInspectorSlidersAndMaps => {
            let idx = st.bench_mat_idx.min(ctx.model_mats.0.len().saturating_sub(1));
            let k = st.sub_idx;
            if let Some(entry) = ctx.model_mats.0.get_mut(idx) {
                ctx.ui.tab = RightTab::Inspector;
                ctx.ui.selected = Some(idx);
                match k {
                    0..=5 => {
                        let t = k as f32 / 5.0;
                        entry.roughness = 0.1 + 0.8 * t;
                        entry.metallic = t;
                        entry.specular = 0.2 + 0.7 * t;
                        entry.clearcoat = t * 0.5;
                        entry.normal = t * 1.6;
                        entry.ao = t;
                        arunika_ui::apply_material(entry, &mut ctx.std_mats);
                    }
                    6 => {
                        entry.normal_flip_y = !entry.normal_flip_y;
                        entry.roughness_invert = !entry.roughness_invert;
                        entry.depth_invert = !entry.depth_invert;
                        arunika_ui::apply_material(entry, &mut ctx.std_mats);
                    }
                    7 => {
                        entry.normal_flip_y = !entry.normal_flip_y;
                        entry.roughness_invert = !entry.roughness_invert;
                        entry.depth_invert = !entry.depth_invert;
                        entry.metallic = 0.0;
                        entry.roughness = 0.65;
                        entry.normal = 1.0;
                        arunika_ui::apply_material(entry, &mut ctx.std_mats);
                    }
                    8..=10 => {
                        entry.uv_stretch = [1.0 + (k - 8) as f32 * 0.25, 1.0];
                        entry.uv_rotate_deg = (k - 8) as f32 * 15.0;
                        arunika_ui::apply_uvs(entry, &mut ctx.meshes);
                    }
                    11 => {
                        entry.uv_stretch = [1.0, 1.0];
                        entry.uv_rotate_deg = 0.0;
                        arunika_ui::apply_uvs(entry, &mut ctx.meshes);
                    }
                    _ => {
                        finish_stage(&mut st, Stage::MaterialAutoPbrAndTemplates, "13_material_sliders_maps", true, None);
                        return;
                    }
                }
                st.sub_idx += 1;
            } else {
                finish_stage(&mut st, Stage::MaterialAutoPbrAndTemplates, "13_material_sliders_maps", true, Some("no materials".into()));
            }
        }

        Stage::MaterialAutoPbrAndTemplates => {
            let idx = st.bench_mat_idx.min(ctx.model_mats.0.len().saturating_sub(1));
            let k = st.sub_idx;
            if k == 0 {
                arunika_ui::push_undo(&mut ctx.ui, Some(&ctx.model_mats));
                if !ctx.model_mats.0.is_empty() {
                    ctx.ui.auto_maps_request = Some(idx);
                }
            } else if k == 2 {
                if let Some(entry) = ctx.model_mats.0.get_mut(idx) {
                    arunika_ui::apply_template(entry, "Metal");
                    arunika_ui::apply_material(entry, &mut ctx.std_mats);
                }
            } else if k == 4 {
                if let Some(entry) = ctx.model_mats.0.get_mut(idx) {
                    arunika_ui::apply_template(entry, "Transparent");
                    arunika_ui::apply_material(entry, &mut ctx.std_mats);
                }
            } else if k == 6 && !ctx.model_mats.0.is_empty() {
                ctx.ui.pending_arch_preset = Some((idx, "Arch:Marble"));
            } else if k == 9 && !ctx.model_mats.0.is_empty() {
                ctx.ui.pending_arch_preset = Some((idx, "Arch:BrushedSteel"));
            } else if k == 12 {
                let _ = arunika_ui::undo_edit_with_mats(&mut ctx.ui, Some(&ctx.model_mats));
            } else if k == 14 {
                let _ = arunika_ui::redo_edit_with_mats(&mut ctx.ui, Some(&ctx.model_mats));
                let _ = arunika_ui::undo_edit_with_mats(&mut ctx.ui, Some(&ctx.model_mats));
            } else if k >= 16 {
                finish_stage(&mut st, Stage::LightsSpawnEditMoveDelete, "14_material_autopbr_templates", true, None);
                return;
            }
            st.sub_idx += 1;
        }

        Stage::LightsSpawnEditMoveDelete => {
            let k = st.sub_idx;
            let pos = ctx.orbit.target + Vec3::new(0.0, 1.8, 0.0);
            match k {
                0 => {
                    st.bench_light_start_len = ctx.ui.added_lights.len();
                    for kind in [LightKind::Point, LightKind::Spot, LightKind::Rect, LightKind::Strip, LightKind::Disc] {
                        let ls = lights::default_state(kind, pos);
                        lights::spawn_light(
                            &mut ctx.commands,
                            &mut ctx.meshes,
                            &mut ctx.std_mats,
                            &mut ctx.ui.added_lights,
                            ls,
                        );
                    }
                }
                1..=4 => {
                    let start = st.bench_light_start_len;
                    for item in ctx.ui.added_lights.iter_mut().skip(start) {
                        item.state.intensity += 500.0;
                        item.state.position[1] += 0.25;
                        item.state.cast_shadow = (k % 2) == 1;
                    }
                }
                5 => {
                    while ctx.ui.added_lights.len() > st.bench_light_start_len {
                        if let Some(removed) = ctx.ui.added_lights.pop() {
                            if let Ok(mut ec) = ctx.commands.get_entity(removed.entity) {
                                ec.despawn();
                            }
                        }
                    }
                }
                _ if k >= 7 => {
                    finish_stage(&mut st, Stage::ToolsOutlinerLayersScenes, "15_lights_spawn_edit_delete", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::ToolsOutlinerLayersScenes => {
            let k = st.sub_idx;
            match k {
                0 => { ctx.ui.viewport_tool = ViewportTool::Picker; ctx.ui.transform_tool = TransformTool::Move; }
                1 => { ctx.ui.transform_tool = TransformTool::Rotate; }
                2 => { ctx.ui.transform_tool = TransformTool::Scale; }
                3 => { ctx.ui.transform_tool = TransformTool::Rect; }
                4 => {
                    ctx.ui.viewport_tool = ViewportTool::Orbit;
                    ctx.ui.transform_tool = TransformTool::Select;
                    if let Some((layer_name, _)) = ctx.info.layers.first() {
                        ctx.ui.hidden_layers.push(layer_name.clone());
                    }
                }
                6 => {
                    ctx.ui.hidden_layers.clear();
                    if !ctx.info.scenes.is_empty() {
                        ctx.ui.scene_request = Some(0);
                    }
                }
                _ if k >= 9 => {
                    finish_stage(&mut st, Stage::SectionCutSliderDrag, "16_tools_layers_scenes", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::SectionCutSliderDrag => {
            let k = st.sub_idx;
            match k {
                0 => {
                    ctx.ui.section_cut_enabled = true;
                    ctx.ui.section_axis = 2;
                    ctx.ui.section_offset = 0.25;
                    ctx.ui.section_cut_dirty = true;
                }
                1..=8 => {
                    ctx.ui.section_offset = 0.25 + ((k as f32) * 0.07);
                    ctx.ui.section_cut_dirty = true;
                }
                9 => {
                    ctx.ui.section_axis = 1;
                    ctx.ui.section_flip = true;
                    ctx.ui.section_cut_dirty = true;
                }
                10 => {
                    ctx.ui.section_cut_enabled = false;
                    ctx.ui.section_flip = false;
                    ctx.ui.section_cut_dirty = true;
                }
                _ if k >= 12 => {
                    finish_stage(&mut st, Stage::RealtimeTiledRender, "17_section_cut_slider_drag", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::RealtimeTiledRender => {
            if !st.shot_submitted {
                ctx.studio_job.engine = RenderEngineKind::RealtimeTiled;
                ctx.ui.render_resolution = RenderResolution::P720;
                ctx.ui.render_quality = RenderQuality::Medium;
                st.shot_out = st.work_dir.join("bench_tiled_720p.png");
                let _ = std::fs::remove_file(&st.shot_out);
                ctx.ui.clean_shot_requested = Some(CleanShotRequest {
                    out: st.shot_out.clone(),
                    queue_entry: None,
                    preview: false,
                    quality: RenderQuality::Medium,
                });
                st.shot_submitted = true;
                return;
            }
            let elapsed_s = st.stage_started_at.unwrap().elapsed().as_secs_f32();
            let busy = ctx.ui.clean_shot_requested.is_some()
                || ctx.shot_job.active.is_some()
                || ctx.tiled_job.as_ref().map_or(false, |t| t.is_active())
                || ctx.ui.render_inflight;
            if !busy && st.stage_frames >= 6 {
                let sz = std::fs::metadata(&st.shot_out).map(|m| m.len()).unwrap_or(0);
                let ok = sz > 5_000;
                finish_stage(
                    &mut st,
                    Stage::StudioGpuPathtracerRender,
                    "18_realtime_tiled_render",
                    ok,
                    Some(format!("out_bytes={sz}")),
                );
            } else if elapsed_s > 45.0 {
                finish_stage(
                    &mut st,
                    Stage::StudioGpuPathtracerRender,
                    "18_realtime_tiled_render",
                    false,
                    Some("timed out waiting for tiled render".into()),
                );
            }
        }

        Stage::StudioGpuPathtracerRender => {
            if !st.shot_submitted {
                ctx.studio_job.engine = RenderEngineKind::StudioPathTrace;
                ctx.studio_job.spp_override = Some(8);
                ctx.ui.render_resolution = RenderResolution::P720;
                ctx.ui.render_quality = RenderQuality::Medium;
                st.shot_out = st.work_dir.join("bench_studio_pt_720p.png");
                let _ = std::fs::remove_file(&st.shot_out);
                ctx.ui.clean_shot_requested = Some(CleanShotRequest {
                    out: st.shot_out.clone(),
                    queue_entry: None,
                    preview: false,
                    quality: RenderQuality::Medium,
                });
                st.shot_submitted = true;
                return;
            }
            let elapsed_s = st.stage_started_at.unwrap().elapsed().as_secs_f32();
            let busy = ctx.ui.clean_shot_requested.is_some()
                || ctx.studio_job.is_active()
                || ctx.ui.render_inflight;
            if !busy && st.stage_frames >= 6 {
                let sz = std::fs::metadata(&st.shot_out).map(|m| m.len()).unwrap_or(0);
                let ok = sz > 5_000;
                ctx.studio_job.spp_override = None;
                finish_stage(
                    &mut st,
                    Stage::LivePtPreviewAndOrbit,
                    "19_studio_gpu_pt_render",
                    ok,
                    Some(format!("out_bytes={sz}")),
                );
            } else if elapsed_s > 90.0 {
                ctx.studio_job.cancel();
                ctx.studio_job.spp_override = None;
                finish_stage(
                    &mut st,
                    Stage::LivePtPreviewAndOrbit,
                    "19_studio_gpu_pt_render",
                    false,
                    Some("timed out waiting for studio PT render".into()),
                );
            }
        }

        Stage::LivePtPreviewAndOrbit => {
            let k = st.sub_idx;
            match k {
                0 => {
                    ctx.studio_job.engine = RenderEngineKind::StudioPathTrace;
                    ctx.studio_job.live_pt_enabled = true;
                }
                45 => {
                    // Orbit camera while Live PT active to test cancellation & cache reuse
                    ctx.orbit.yaw += 0.25;
                }
                90 => {
                    ctx.studio_job.live_pt_enabled = false;
                    ctx.studio_job.engine = RenderEngineKind::RealtimeTiled;
                }
                _ if k >= 94 => {
                    finish_stage(&mut st, Stage::ProjectSaveLoadRoundtrip, "20_live_pt_preview_orbit", true, None);
                    return;
                }
                _ => {}
            }
            st.sub_idx += 1;
        }

        Stage::ProjectSaveLoadRoundtrip => {
            let anka = st.work_dir.join("bench_roundtrip.anka");
            let proj = project::collect(
                &ctx.model_path.0,
                &ctx.sun,
                &ctx.ui,
                &ctx.orbit,
                &ctx.model_mats.0,
            );
            let save_res = project::save_to(&anka, &proj);
            let load_res = save_res
                .as_ref()
                .ok()
                .and_then(|()| project::load_from(&anka).ok());
            let ok = save_res.is_ok() && load_res.is_some();
            let note = if ok {
                format!("anka_bytes={}", std::fs::metadata(&anka).map(|m| m.len()).unwrap_or(0))
            } else {
                format!("save={save_res:?}")
            };
            finish_stage(&mut st, Stage::Done, "21_project_save_load", ok, Some(note));
            write_report_and_exit(&mut st, &mut ctx, &out_json);
        }

        Stage::Done => {}
    }
}
