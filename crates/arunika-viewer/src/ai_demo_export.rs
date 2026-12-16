//! Automated live AI Render Director demo frame exporter (`--export-ai-demo-dir`).
//! Captures sequential primary-window screenshots across typing, real AI look-dev execution,
//! completion, and interactive Before/After A/B split without touching external desktop grabbers.

use crate::ai_director::{AiDirectorState, AiLogKind};
use crate::arunika_ui::{DisplayMode, GroundKind, ModelInfo, ModelMaterials, SkyMode, UiState};
use crate::hdr_studio::HdrStudioState;
use crate::{OrbitState, SunSettings};
use bevy::prelude::*;
use bevy::render::view::window::screenshot::{Screenshot, ScreenshotCaptured};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AiDemoStage {
    WaitScene,
    IntroHold,
    TypingPrompt,
    PostTypeHold,
    SubmitPrompt,
    WaitAiRun,
    ResultHold,
    CompareSweep,
    Done,
}

#[derive(Resource)]
pub(crate) struct AiDemoExportState {
    pub dir: Option<PathBuf>,
    pub stage: AiDemoStage,
    pub frame_index: u32,
    pub settle_frames: u32,
    pub typed_chars: usize,
    pub hold_counter: u32,
    pub saw_running: bool,
    pub last_log_len: usize,
    pub started_run_at: Option<Instant>,
    pub last_capture_at: Option<Instant>,
    pub capture_in_flight: Arc<AtomicBool>,
    pub saved_completed_still: bool,
    pub prompt_text: String,
}

impl AiDemoExportState {
    pub fn with_dir(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            stage: AiDemoStage::WaitScene,
            frame_index: 0,
            settle_frames: 12,
            typed_chars: 0,
            hold_counter: 0,
            saw_running: false,
            last_log_len: 0,
            started_run_at: None,
            last_capture_at: None,
            capture_in_flight: Arc::new(AtomicBool::new(false)),
            saved_completed_still: false,
            prompt_text: "Keep the current camera angle. Detect all textures and apply realistic PBR roughness and metallic values for concrete, wood, and reflective glass, then set weather to golden sunset dusk with cloud amount 0.55 and warm interior lights.".to_string(),
        }
    }
}

fn spawn_png_capture(
    commands: &mut Commands,
    path: PathBuf,
    in_flight: &Arc<AtomicBool>,
) {
    in_flight.store(true, Ordering::SeqCst);
    let flag = Arc::clone(in_flight);
    commands
        .spawn(Screenshot::primary_window())
        .observe(move |captured: On<ScreenshotCaptured>| {
            if let Ok(dyn_img) = captured.image.clone().try_into_dynamic() {
                let _ = dyn_img.to_rgb8().save(&path);
            }
            flag.store(false, Ordering::SeqCst);
        });
}

fn capture_next_frame(
    commands: &mut Commands,
    dir: &Path,
    state: &mut AiDemoExportState,
) {
    let idx = state.frame_index;
    state.frame_index += 1;
    let path = dir.join("frames").join(format!("f_{idx:05}.png"));
    spawn_png_capture(commands, path, &state.capture_in_flight);
    state.last_capture_at = Some(Instant::now());
}

fn write_demo_report(
    dir: &Path,
    ai: &AiDirectorState,
    ui_state: &UiState,
    sun: &SunSettings,
    model_mats: &ModelMaterials,
) {
    let edited_materials_count = model_mats
        .0
        .iter()
        .filter(|m| m.user_edited || (m.roughness - 0.5).abs() > 0.03 || m.metallic > 0.05)
        .count();
    let logs: Vec<_> = ai
        .logs
        .iter()
        .map(|entry| {
            let kind = match entry.kind {
                AiLogKind::Info => "Info",
                AiLogKind::Assistant => "Assistant",
                AiLogKind::ToolCall => "ToolCall",
                AiLogKind::ToolResult => "ToolResult",
                AiLogKind::Warning => "Warning",
                AiLogKind::Error => "Error",
            };
            json!({
                "kind": kind,
                "message": entry.message,
            })
        })
        .collect();
    let report = json!({
        "status": ai.status_text,
        "provider": format!("{:?}", ai.config.provider),
        "model": ai.config.active_model(),
        "input_tokens": ai.last_usage.input_tokens,
        "output_tokens": ai.last_usage.output_tokens,
        "sun_elevation_deg": sun.elevation_deg,
        "sun_azimuth_deg": sun.azimuth_deg,
        "sun_kelvin": sun.temperature_kelvin,
        "cloud_on": ui_state.cloud_on,
        "cloud_amount": ui_state.cloud_amount,
        "fog_density": ui_state.fog_density,
        "added_lights_count": ui_state.added_lights.len(),
        "edited_materials_count": edited_materials_count,
        "logs": logs,
    });
    if let Ok(text) = serde_json::to_string_pretty(&report) {
        let _ = std::fs::write(dir.join("ai_demo_report.json"), text);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_ai_demo_export(
    mut state: ResMut<AiDemoExportState>,
    mut commands: Commands,
    mut ui_state: ResMut<UiState>,
    mut sun: ResMut<SunSettings>,
    mut orbit: ResMut<OrbitState>,
    info: Res<ModelInfo>,
    model_mats: Res<ModelMaterials>,
    mut ai: ResMut<AiDirectorState>,
    mut hdr_studio: ResMut<HdrStudioState>,
    mut exit: MessageWriter<bevy::app::AppExit>,
) {
    let Some(out_dir) = state.dir.clone() else {
        return;
    };
    if state.stage == AiDemoStage::Done {
        return;
    }
    if ui_state.loading || info.triangles == 0 {
        return;
    }
    if state.capture_in_flight.load(Ordering::SeqCst) {
        return;
    }
    if ai.hide_overlays_for_capture
        || ai.queued_capture.is_some()
        || ai.pending_capture.is_some()
    {
        return;
    }
    if state.settle_frames > 0 {
        state.settle_frames -= 1;
        return;
    }

    match state.stage {
        AiDemoStage::WaitScene => {
            let _ = std::fs::create_dir_all(out_dir.join("frames"));
            let bmin = Vec3::from_array(info.bounds_min);
            let bmax = Vec3::from_array(info.bounds_max);
            let center = (bmin + bmax) * 0.5;
            let radius = ((bmax - bmin).length() * 0.5).max(1.0);
            let fov_h = 50.0_f32;
            orbit.target = center;
            orbit.yaw = 38.0_f32.to_radians();
            orbit.pitch = 22.0_f32.to_radians();
            orbit.distance = (radius / (fov_h.to_radians() * 0.5).tan()) * 1.48;
            ui_state.fov_h_deg = fov_h;
            ui_state.display_mode = DisplayMode::Perspective;
            ui_state.vertical_shift = 0.0;
            sun.elevation_deg = 42.0;
            sun.azimuth_deg = 128.0;
            sun.intensity = 78_000.0;
            sun.temperature_kelvin = 5600.0;
            ui_state.sky_mode = SkyMode::GeoSky;
            ui_state.env_intensity = 1.0;
            ui_state.cloud_on = false;
            ui_state.cloud_amount = 0.0;
            ui_state.fog_density = 0.0;
            ui_state.ground_kind = GroundKind::Grass;
            ui_state.exposure_ev = 0.0;
            ui_state.auto_exposure = true;
            ui_state.ssao_enabled = true;

            ai.panel_open = true;
            ai.settings_open = false;
            ai.prompt_draft.clear();
            ai.logs.clear();

            state.stage = AiDemoStage::IntroHold;
            state.hold_counter = 10;
            state.settle_frames = 10;
        }
        AiDemoStage::IntroHold => {
            capture_next_frame(&mut commands, &out_dir, &mut state);
            if state.hold_counter > 1 {
                state.hold_counter -= 1;
                state.settle_frames = 1;
            } else {
                state.typed_chars = 0;
                state.stage = AiDemoStage::TypingPrompt;
                state.settle_frames = 1;
            }
        }
        AiDemoStage::TypingPrompt => {
            let total_chars = state.prompt_text.chars().count();
            let next_chars = (state.typed_chars + 5).min(total_chars);
            ai.prompt_draft = state.prompt_text.chars().take(next_chars).collect();
            state.typed_chars = next_chars;
            capture_next_frame(&mut commands, &out_dir, &mut state);
            if next_chars >= total_chars {
                state.stage = AiDemoStage::PostTypeHold;
                state.hold_counter = 8;
                state.settle_frames = 1;
            } else {
                state.settle_frames = 1;
            }
        }
        AiDemoStage::PostTypeHold => {
            capture_next_frame(&mut commands, &out_dir, &mut state);
            if state.hold_counter > 1 {
                state.hold_counter -= 1;
                state.settle_frames = 1;
            } else {
                state.stage = AiDemoStage::SubmitPrompt;
                state.settle_frames = 1;
            }
        }
        AiDemoStage::SubmitPrompt => {
            ai.start_run_req = Some(state.prompt_text.clone());
            state.started_run_at = Some(Instant::now());
            state.last_log_len = ai.logs.len();
            state.saw_running = false;
            state.last_capture_at = Some(Instant::now());
            state.stage = AiDemoStage::WaitAiRun;
            state.settle_frames = 3;
        }
        AiDemoStage::WaitAiRun => {
            if ai.running {
                state.saw_running = true;
            }
            let finished = (state.saw_running
                && !ai.running
                && ai.start_run_req.is_none())
                || state
                    .started_run_at
                    .map_or(false, |t| t.elapsed() > Duration::from_secs(90));
            if finished {
                write_demo_report(&out_dir, &ai, &ui_state, &sun, &model_mats);
                state.stage = AiDemoStage::ResultHold;
                state.hold_counter = 26;
                state.saved_completed_still = false;
                state.settle_frames = 4;
                return;
            }
            let log_changed = ai.logs.len() != state.last_log_len;
            let timer_due = state
                .last_capture_at
                .map_or(true, |t| t.elapsed() >= Duration::from_millis(500));
            if log_changed || timer_due {
                state.last_log_len = ai.logs.len();
                capture_next_frame(&mut commands, &out_dir, &mut state);
                state.settle_frames = 1;
            }
        }
        AiDemoStage::ResultHold => {
            if !state.saved_completed_still {
                state.saved_completed_still = true;
                spawn_png_capture(
                    &mut commands,
                    out_dir.join("completed_studio.png"),
                    &state.capture_in_flight,
                );
                state.settle_frames = 1;
                return;
            }
            capture_next_frame(&mut commands, &out_dir, &mut state);
            if state.hold_counter > 1 {
                state.hold_counter -= 1;
                state.settle_frames = 1;
            } else if ai.status_text == "Completed"
                && ai.before_preview.is_some()
                && ai.after_preview.is_some()
            {
                ui_state.open_hdr_compare_ai_req = true;
                ai.panel_open = false;
                hdr_studio.ab_split = 0.20;
                state.stage = AiDemoStage::CompareSweep;
                state.hold_counter = 24;
                state.settle_frames = 4;
            } else {
                state.stage = AiDemoStage::Done;
                exit.write(bevy::app::AppExit::Success);
            }
        }
        AiDemoStage::CompareSweep => {
            let step_idx = 24_u32.saturating_sub(state.hold_counter) as f32;
            let t = (step_idx / 23.0).clamp(0.0, 1.0);
            let split = if t <= 0.55 {
                let u = t / 0.55;
                0.15 + 0.70 * u
            } else {
                let u = (t - 0.55) / 0.45;
                0.85 - 0.35 * u
            };
            hdr_studio.ab_split = split;
            capture_next_frame(&mut commands, &out_dir, &mut state);
            if state.hold_counter > 1 {
                state.hold_counter -= 1;
                state.settle_frames = 1;
            } else {
                state.stage = AiDemoStage::Done;
                exit.write(bevy::app::AppExit::Success);
            }
        }
        AiDemoStage::Done => {}
    }
}
