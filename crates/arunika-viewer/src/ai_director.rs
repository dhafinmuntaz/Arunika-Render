//! In-app AI Render Director ECS bridge: scene inspection, material swatch contact-sheet
//! synthesis, atomic 11-tool execution, full `ProjectFile` + texture-handle Undo Checkpoint,
//! and fast 1-frame cropped viewport preview capture.

use arunika_ai::auth::{
    cred_target, start_google_oauth_pkce, start_openrouter_oauth_pkce, CredentialStore,
    WindowsCredentialStore,
};
use arunika_ai::privacy::PrivacySanitizer;
use arunika_ai::protocol::{
    fetch_available_models, test_provider_connection, ImageAttachment, TokenUsage,
};
use arunika_ai::providers::{
    default_config_path, is_free_model_id, load_config, save_config, DiscoveredModel,
    ProviderConfig, ProviderId,
};
use arunika_ai::session::{
    run_director_session_with_options, AppToWorker, LogKind, SessionOptions, WorkerToApp,
};
use arunika_ai::telemetry::{
    analyze_rgba_image, analyze_texture_rgba, build_material_swatch_contact_sheet,
    encode_image_jpeg_base64, PhotometricTelemetry, SwatchTile,
};
use arunika_ai::tools::{
    AiToolCall, CameraPatch, EnvironmentPatch, LightOp, MaterialPatch, PostFxPatch,
    RenderPatch, SceneOp, ViewOp,
};
use crate::arunika_ui::{
    add_camera_movement, apply_day_preset, apply_material, apply_night_preset, apply_template,
    apply_uvs, aspect_ratio_from_name, notify, queue_entry_from_view, screenshot_path,
    CompositionGrid, CustomScene, DisplayMode, GroundKind, MatEntry, ModelInfo, ModelMaterials,
    ModelPath, RenderMode, RenderQuality, RenderResolution, SceneLook, SkyMode, TourWaypoint,
    UiState, ViewPreset,
};
use crate::library;
use crate::lights::{self, LightKind, LightState};
use crate::project::{self, ProjectFile};
use crate::render_engine::fsm::RenderEngineKind;
use crate::render_engine::studio_pathtracer::StudioPathTraceJob;
use crate::render_engine::LatestRenderBuffer;
use crate::template_textures::{
    apply_arch_preset_scalars, apply_pack_to_entry, canonical_template_name, TemplateTextureCache,
};
use crate::{OrbitState, SunSettings};
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::mesh::VertexAttributeValues;
use bevy::render::view::window::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::render::view::Tonemapping;
use bevy::window::PrimaryWindow;
use bevy_egui::egui;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AiLogKind {
    Info,
    Assistant,
    ToolCall,
    ToolResult,
    Warning,
    Error,
}

#[derive(Clone, Debug)]
pub(crate) struct AiLogEntry {
    pub kind: AiLogKind,
    pub message: String,
}

#[derive(Clone)]
pub(crate) struct MatHandlesSnapshot {
    pub base_tex: Option<Handle<Image>>,
    pub base_has_alpha: bool,
    pub normal_tex: Option<Handle<Image>>,
    pub normal_src_tex: Option<Handle<Image>>,
    pub occlusion_tex: Option<Handle<Image>>,
    pub occlusion_src_tex: Option<Handle<Image>>,
    pub metal_rough_tex: Option<Handle<Image>>,
    pub metal_src_tex: Option<Handle<Image>>,
    pub rough_src_tex: Option<Handle<Image>>,
    pub depth_tex: Option<Handle<Image>>,
}

#[derive(Clone, Debug)]
pub(crate) struct CameraLockSnapshot {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_h_deg: f32,
    pub focal_mm: f32,
    pub display_mode: DisplayMode,
    pub vertical_shift: f32,
}

impl CameraLockSnapshot {
    pub fn capture(orbit: &OrbitState, ui: &UiState) -> Self {
        Self {
            target: orbit.target,
            yaw: orbit.yaw,
            pitch: orbit.pitch,
            distance: orbit.distance,
            fov_h_deg: ui.fov_h_deg,
            focal_mm: ui.focal_mm,
            display_mode: ui.display_mode,
            vertical_shift: ui.vertical_shift,
        }
    }

    pub fn restore(&self, orbit: &mut OrbitState, ui: &mut UiState) {
        orbit.target = self.target;
        orbit.yaw = self.yaw;
        orbit.pitch = self.pitch;
        orbit.distance = self.distance;
        ui.fov_h_deg = self.fov_h_deg;
        ui.focal_mm = self.focal_mm;
        ui.display_mode = self.display_mode;
        ui.vertical_shift = self.vertical_shift;
    }
}

#[derive(Clone)]
pub(crate) struct AiCheckpoint {
    pub project: ProjectFile,
    pub mat_handles: HashMap<String, MatHandlesSnapshot>,
    pub engine: RenderEngineKind,
    pub spp_override: Option<u32>,
    pub max_bounces: u32,
    pub template_flow_speed: HashMap<usize, f32>,
    pub captured_at_label: String,
}

#[derive(Clone, Debug)]
pub(crate) struct PendingRenderApproval {
    pub engine: RenderEngineKind,
    pub resolution: RenderResolution,
    pub quality: RenderQuality,
    pub studio_spp: u32,
}

pub(crate) struct ActiveOAuthFlow {
    pub provider: ProviderId,
    pub auth_url: String,
    pub rx: Mutex<Receiver<Result<String, String>>>,
    pub cancel: Arc<AtomicBool>,
}

pub(crate) struct ActiveWorkerRun {
    pub rx_from_worker: Mutex<Receiver<WorkerToApp>>,
    pub tx_to_worker: Sender<AppToWorker>,
    pub cancel: Arc<AtomicBool>,
}

pub(crate) struct PendingViewportCapture {
    pub rx: Mutex<Receiver<Result<image::RgbaImage, String>>>,
    pub started_at: Instant,
    pub purpose: CapturePurpose,
    pub crop_rect_px: Option<[u32; 4]>,
}

#[derive(Clone)]
pub(crate) enum CapturePurpose {
    InitialBeforeForSession { user_goal: String },
    WorkerPreviewTool { call_id: String, include_swatch_hint: bool },
    ManualAfterSnapshot,
}

#[derive(Resource)]
pub(crate) struct AiDirectorState {
    pub panel_open: bool,
    pub settings_open: bool,
    pub config: ProviderConfig,
    pub config_path: PathBuf,
    pub api_key_draft: String,
    pub stored_keys: HashSet<ProviderId>,
    pub prompt_draft: String,
    pub running: bool,
    pub status_text: String,
    pub iter_progress: (u8, u8),
    pub last_usage: TokenUsage,
    pub logs: Vec<AiLogEntry>,
    pub checkpoint: Option<AiCheckpoint>,
    pub before_preview: Option<image::RgbaImage>,
    pub after_preview: Option<image::RgbaImage>,
    pub preview_pair_generation: u64,
    pub pending_render_approval: Option<PendingRenderApproval>,
    pub test_rx: Option<Mutex<Receiver<(ProviderId, Result<String, String>)>>>,
    pub test_status: Option<String>,
    pub scanned_models: std::collections::HashMap<ProviderId, Vec<DiscoveredModel>>,
    pub scan_rx: Option<Mutex<Receiver<(ProviderId, Result<Vec<DiscoveredModel>, String>)>>>,
    pub scan_status: Option<String>,
    pub scan_models_req: bool,
    pub model_search: String,
    pub auto_scanned_initial: bool,
    pub oauth: Option<ActiveOAuthFlow>,
    pub worker: Option<ActiveWorkerRun>,
    pub pending_capture: Option<PendingViewportCapture>,
    /// Deferred screenshot `(remaining_frames_hidden, purpose)` so floating AI/Compare overlays hide cleanly before capture.
    pub queued_capture: Option<(u8, CapturePurpose)>,
    pub hide_overlays_for_capture: bool,
    pub reopen_panel_after_compare: bool,
    pub compare_was_open: bool,
    pub sanitizer: PrivacySanitizer,
    pub lock_camera: bool,
    pub locked_camera_snapshot: Option<CameraLockSnapshot>,
    /// Pending UI requests triggered from `ai_panel.rs`.
    pub start_run_req: Option<String>,
    pub cancel_run_req: bool,
    pub revert_checkpoint_req: bool,
    pub approve_render_req: bool,
    pub test_connection_req: bool,
    pub start_oauth_req: Option<ProviderId>,
    pub cancel_oauth_req: bool,
    pub save_key_req: Option<(ProviderId, String)>,
    pub clear_key_req: Option<ProviderId>,
}

impl Default for AiDirectorState {
    fn default() -> Self {
        Self::new()
    }
}

impl AiDirectorState {
    pub fn new() -> Self {
        let config_path = default_config_path();
        let config = load_config(&config_path);
        let mut stored_keys = HashSet::new();
        let store = WindowsCredentialStore;
        for &pid in ProviderId::all() {
            if store.has_secret(&cred_target(pid)) {
                stored_keys.insert(pid);
            }
        }
        let has_current = stored_keys.contains(&config.provider);
        Self {
            panel_open: false,
            settings_open: !has_current,
            config,
            config_path,
            api_key_draft: String::new(),
            stored_keys,
            prompt_draft: String::new(),
            running: false,
            status_text: "Ready".to_string(),
            iter_progress: (0, 0),
            last_usage: TokenUsage::default(),
            logs: Vec::new(),
            checkpoint: None,
            before_preview: None,
            after_preview: None,
            preview_pair_generation: 0,
            pending_render_approval: None,
            test_rx: None,
            test_status: None,
            scanned_models: std::collections::HashMap::new(),
            scan_rx: None,
            scan_status: None,
            scan_models_req: false,
            model_search: String::new(),
            auto_scanned_initial: false,
            oauth: None,
            worker: None,
            pending_capture: None,
            queued_capture: None,
            hide_overlays_for_capture: false,
            reopen_panel_after_compare: false,
            compare_was_open: false,
            sanitizer: PrivacySanitizer::new(true),
            lock_camera: true,
            locked_camera_snapshot: None,
            start_run_req: None,
            cancel_run_req: false,
            revert_checkpoint_req: false,
            approve_render_req: false,
            test_connection_req: false,
            start_oauth_req: None,
            cancel_oauth_req: false,
            save_key_req: None,
            clear_key_req: None,
        }
    }

    pub fn push_log(&mut self, kind: AiLogKind, msg: impl Into<String>) {
        self.logs.push(AiLogEntry {
            kind,
            message: msg.into(),
        });
        if self.logs.len() > 200 {
            let excess = self.logs.len() - 200;
            self.logs.drain(..excess);
        }
    }

    pub fn current_provider_has_secret(&self) -> bool {
        self.stored_keys.contains(&self.config.provider)
    }

    pub fn save_config_now(&self) {
        let _ = save_config(&self.config_path, &self.config);
    }
}

/// Nested read-only viewport raycast queries (keeps `AiDirectorParams` <= 16 SystemParam fields).
#[derive(SystemParam)]
pub(crate) struct AiViewportQueries<'w, 's> {
    pub cam_q: Query<'w, 's, (&'static Camera, &'static GlobalTransform), With<crate::MainCamera>>,
    pub vis_q: Query<'w, 's, &'static Visibility>,
    pub gt_q: Query<'w, 's, &'static GlobalTransform, With<crate::ModelMesh>>,
    pub ground_q: Query<'w, 's, (&'static Mesh3d, &'static GlobalTransform), With<crate::Ground>>,
}

/// Bundled Bevy ECS parameters for `sync_ai_director` (stays comfortably under 16 params).
#[derive(SystemParam)]
pub(crate) struct AiDirectorParams<'w, 's> {
    pub ui_state: ResMut<'w, UiState>,
    pub sun: ResMut<'w, SunSettings>,
    pub orbit: ResMut<'w, OrbitState>,
    pub info: Res<'w, ModelInfo>,
    pub model_path: Res<'w, ModelPath>,
    pub model_mats: ResMut<'w, ModelMaterials>,
    pub std_mats: ResMut<'w, Assets<StandardMaterial>>,
    pub meshes: ResMut<'w, Assets<Mesh>>,
    pub images: ResMut<'w, Assets<Image>>,
    pub tpl_cache: ResMut<'w, TemplateTextureCache>,
    pub pt_job: ResMut<'w, StudioPathTraceJob>,
    pub latest_buf: Option<Res<'w, LatestRenderBuffer>>,
    pub bvh_cache: Option<ResMut<'w, crate::mesh_bvh::MeshBvhCache>>,
    pub win_q: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    pub vp_q: AiViewportQueries<'w, 's>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_ai_director(
    mut commands: Commands,
    mut ai: ResMut<AiDirectorState>,
    mut p: AiDirectorParams,
) {
    // 1. Handle top-bar open/close toggles & state mirrors.
    if p.ui_state.toggle_ai_director_req {
        p.ui_state.toggle_ai_director_req = false;
        ai.panel_open = !ai.panel_open;
    }
    if p.ui_state.ai_panel_open_mirror != ai.panel_open {
        p.ui_state.ai_panel_open_mirror = ai.panel_open;
    }
    let has_latest_hdr = p
        .latest_buf
        .as_ref()
        .and_then(|b| b.hdr.as_ref())
        .is_some();
    if p.ui_state.has_latest_hdr != has_latest_hdr {
        p.ui_state.has_latest_hdr = has_latest_hdr;
    }

    // 2. Credential save / clear requests (Windows Credential Manager).
    if let Some((pid, secret)) = ai.save_key_req.take() {
        let trimmed = secret.trim();
        if trimmed.is_empty() {
            notify(&mut p.ui_state, "Enter a non-empty API key before saving.");
        } else {
            let store = WindowsCredentialStore;
            match store.save_secret(&cred_target(pid), trimmed) {
                Ok(()) => {
                    ai.stored_keys.insert(pid);
                    ai.api_key_draft.clear();
                    if pid == ProviderId::GoogleGemini {
                        ai.config.use_bearer_oauth = false;
                        ai.save_config_now();
                    }
                    let vault_label = if cfg!(windows) {
                        "Windows Credential Manager"
                    } else {
                        "local secure vault"
                    };
                    ai.test_status = Some(format!(
                        "Saved {} key to {vault_label}.",
                        pid.spec().short_badge
                    ));
                    ai.scan_models_req = true;
                    notify(
                        &mut p.ui_state,
                        format!("{} API key stored securely.", pid.spec().short_badge),
                    );
                }
                Err(e) => {
                    ai.test_status = Some(e.clone());
                    notify(&mut p.ui_state, e);
                }
            }
        }
    }

    if let Some(pid) = ai.clear_key_req.take() {
        let store = WindowsCredentialStore;
        match store.delete_secret(&cred_target(pid)) {
            Ok(()) => {
                ai.stored_keys.remove(&pid);
                ai.test_status = Some(format!("Cleared stored {} credential.", pid.spec().short_badge));
                notify(&mut p.ui_state, "Credential deleted.");
            }
            Err(e) => {
                ai.test_status = Some(e.clone());
                notify(&mut p.ui_state, e);
            }
        }
    }

    // 3. Browser OAuth PKCE start / cancel / poll.
    if ai.cancel_oauth_req {
        ai.cancel_oauth_req = false;
        if let Some(flow) = ai.oauth.take() {
            flow.cancel.store(true, Ordering::Relaxed);
            ai.test_status = Some("OAuth sign-in cancelled.".to_string());
        }
    }

    if let Some(pid) = ai.start_oauth_req.take() {
        if let Some(old) = ai.oauth.take() {
            old.cancel.store(true, Ordering::Relaxed);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let started = match pid {
            ProviderId::OpenRouter => start_openrouter_oauth_pkce(cancel.clone()),
            ProviderId::GoogleGemini => {
                start_google_oauth_pkce(ai.config.google_oauth_client_id.clone(), cancel.clone())
            }
            _ => Err(format!("{} uses an API key (OAuth not offered).", pid.spec().short_badge)),
        };
        match started {
            Ok((auth_url, rx)) => {
                ai.test_status = Some(format!(
                    "Browser opened for {} sign-in. Waiting for callback...",
                    pid.spec().short_badge
                ));
                ai.oauth = Some(ActiveOAuthFlow {
                    provider: pid,
                    auth_url,
                    rx: Mutex::new(rx),
                    cancel,
                });
            }
            Err(e) => {
                ai.test_status = Some(e.clone());
                notify(&mut p.ui_state, e);
            }
        }
    }

    let oauth_done = ai.oauth.as_ref().and_then(|flow| {
        let rx = flow.rx.lock().ok()?;
        match rx.try_recv() {
            Ok(res) => Some((flow.provider, res)),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some((flow.provider, Err("OAuth worker disconnected.".to_string())))
            }
        }
    });
    if let Some((pid, res)) = oauth_done {
        ai.oauth = None;
        match res {
            Ok(token) => {
                let store = WindowsCredentialStore;
                if let Err(e) = store.save_secret(&cred_target(pid), &token) {
                    ai.test_status = Some(e.clone());
                    notify(&mut p.ui_state, e);
                } else {
                    ai.stored_keys.insert(pid);
                    if pid == ProviderId::GoogleGemini {
                        ai.config.use_bearer_oauth = true;
                        ai.save_config_now();
                    }
                    ai.settings_open = false;
                    ai.scan_models_req = true;
                    let msg = format!("Signed in to {} cleanly via OAuth PKCE!", pid.spec().short_badge);
                    ai.test_status = Some(msg.clone());
                    notify(&mut p.ui_state, msg);
                }
            }
            Err(e) => {
                ai.test_status = Some(e.clone());
                notify(&mut p.ui_state, e);
            }
        }
    }

    // 4. Connection probe trigger & poll.
    if ai.test_connection_req {
        ai.test_connection_req = false;
        let cfg = ai.config.clone();
        let store = WindowsCredentialStore;
        let secret = store.load_secret(&cred_target(cfg.provider)).ok().flatten();
        let pid = cfg.provider;
        let (tx, rx) = mpsc::channel();
        ai.test_status = Some(format!("Testing {}...", pid.spec().short_badge));
        ai.test_rx = Some(Mutex::new(rx));
        std::thread::spawn(move || {
            let res = test_provider_connection(&cfg, secret.as_deref());
            let _ = tx.send((pid, res));
        });
    }

    let test_done = ai.test_rx.as_ref().and_then(|mtx| {
        let rx = mtx.lock().ok()?;
        match rx.try_recv() {
            Ok(r) => Some(r),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some((
                ai.config.provider,
                Err("Connection test worker disconnected.".to_string()),
            )),
        }
    });
    if let Some((_pid, res)) = test_done {
        ai.test_rx = None;
        match res {
            Ok(msg) => {
                ai.test_status = Some(msg.clone());
                notify(&mut p.ui_state, msg);
            }
            Err(e) => {
                ai.test_status = Some(e.clone());
                notify(&mut p.ui_state, e);
            }
        }
    }

    // 4b. Auto-scan available provider models once the AI panel opens for a connected provider (or OpenRouter).
    if ai.panel_open
        && !ai.auto_scanned_initial
        && !ai.scanned_models.contains_key(&ai.config.provider)
        && ai.scan_rx.is_none()
        && (ai.current_provider_has_secret()
            || ai.config.provider == ProviderId::OpenRouter
            || (ai.config.provider == ProviderId::CustomOpenAiCompatible
                && !ai.config.custom_endpoint.trim().is_empty()))
    {
        ai.auto_scanned_initial = true;
        ai.scan_models_req = true;
    }

    if ai.scan_models_req && ai.scan_rx.is_none() {
        ai.scan_models_req = false;
        let cfg = ai.config.clone();
        let store = WindowsCredentialStore;
        let secret = store.load_secret(&cred_target(cfg.provider)).ok().flatten();
        let pid = cfg.provider;
        let (tx, rx) = mpsc::channel();
        ai.scan_status = Some(format!("Scanning {} models...", pid.spec().short_badge));
        ai.scan_rx = Some(Mutex::new(rx));
        std::thread::spawn(move || {
            let res = fetch_available_models(&cfg, secret.as_deref());
            let _ = tx.send((pid, res));
        });
    }

    let scan_done = ai.scan_rx.as_ref().and_then(|mtx| {
        let rx = mtx.lock().ok()?;
        match rx.try_recv() {
            Ok(r) => Some(r),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some((
                ai.config.provider,
                Err("Model scan worker disconnected.".to_string()),
            )),
        }
    });
    if let Some((pid, res)) = scan_done {
        ai.scan_rx = None;
        match res {
            Ok(models) => {
                let count = models.len();
                let vision_cnt = models.iter().filter(|m| m.supports_vision).count();
                let free_cnt = models.iter().filter(|m| m.is_free).count();
                let mut auto_msg: Option<String> = None;
                if ai.config.provider == pid {
                    let cur = ai.config.active_model().to_string();
                    if !models.iter().any(|m| m.id == cur) {
                        let pick = if ai.config.free_models_only {
                            models
                                .iter()
                                .find(|m| m.is_free && m.supports_vision)
                                .or_else(|| models.iter().find(|m| m.is_free))
                                .or_else(|| models.iter().find(|m| m.supports_vision))
                                .or_else(|| models.first())
                        } else {
                            models
                                .iter()
                                .find(|m| m.supports_vision)
                                .or_else(|| models.first())
                        };
                        if let Some(best) = pick {
                            ai.config.model = best.id.clone();
                            ai.save_config_now();
                            auto_msg = Some(best.id.clone());
                        }
                    }
                }
                ai.scanned_models.insert(pid, models);
                let msg = if let Some(chosen) = auto_msg {
                    format!(
                        "Found {count} {} models ({vision_cnt} Vision, {free_cnt} Free) · auto-selected {chosen}",
                        pid.spec().short_badge
                    )
                } else {
                    format!(
                        "Found {count} {} models ({vision_cnt} Vision, {free_cnt} Free).",
                        pid.spec().short_badge
                    )
                };
                ai.scan_status = Some(msg);
            }
            Err(e) => {
                ai.scan_status = Some(e);
            }
        }
    }

    // 5. Handle Revert Checkpoint & Render Approval.
    if ai.revert_checkpoint_req {
        ai.revert_checkpoint_req = false;
        if let Some(cp) = ai.checkpoint.clone() {
            revert_checkpoint(&mut commands, &cp, &mut p);
            ai.pending_render_approval = None;
            ai.push_log(
                AiLogKind::Info,
                format!("Reverted scene to checkpoint ({}).", cp.captured_at_label),
            );
            notify(&mut p.ui_state, "Reverted all AI Director changes.");
        }
    }

    if ai.approve_render_req {
        ai.approve_render_req = false;
        if let Some(approval) = ai.pending_render_approval.take() {
            p.pt_job.engine = approval.engine;
            p.pt_job.spp_override = Some(approval.studio_spp);
            p.ui_state.render_resolution = approval.resolution;
            p.ui_state.render_quality = approval.quality;
            trigger_single_render_now(&mut p.ui_state, &p.model_path.0);
            ai.push_log(
                AiLogKind::Info,
                format!(
                    "User approved {} render ({:?}).",
                    approval.engine.label(),
                    approval.quality
                ),
            );
        }
    }

    if p.ui_state.hdr_studio_open_mirror {
        ai.compare_was_open = true;
    } else if ai.compare_was_open && ai.reopen_panel_after_compare {
        ai.panel_open = true;
        ai.reopen_panel_after_compare = false;
        ai.compare_was_open = false;
    }

    // 6. Cancel or start AI Director session.
    if ai.cancel_run_req {
        ai.cancel_run_req = false;
        if let Some(w) = ai.worker.take() {
            w.cancel.store(true, Ordering::Relaxed);
        }
        ai.pending_capture = None;
        ai.queued_capture = None;
        ai.hide_overlays_for_capture = false;
        ai.running = false;
        if ai.lock_camera {
            if let Some(snap) = ai.locked_camera_snapshot.take() {
                snap.restore(&mut p.orbit, &mut p.ui_state);
            }
        } else {
            ai.locked_camera_snapshot = None;
        }
        ai.status_text = "Cancelled".to_string();
        ai.push_log(AiLogKind::Warning, "AI Director run cancelled.");
    }

    if let Some(goal) = ai.start_run_req.take() {
        if ai.running {
            notify(&mut p.ui_state, "AI Director is already running.");
        } else if goal.trim().is_empty() {
            notify(&mut p.ui_state, "Enter a rendering goal first.");
        } else {
            begin_director_run(&mut commands, &mut ai, &mut p, goal);
        }
    }

    // 7. Tick deferred clean capture (hides floating AI/Compare overlays for 2 frames) & poll completed screenshot.
    tick_queued_capture(&mut commands, &mut ai, &p);
    poll_pending_capture(&mut ai, &mut p);

    // 8. Poll worker messages and execute requested tools on ECS state.
    let mut worker_msgs = Vec::new();
    let mut disconnected = false;
    if let Some(w) = ai.worker.as_ref() {
        if let Ok(rx) = w.rx_from_worker.lock() {
            loop {
                match rx.try_recv() {
                    Ok(m) => worker_msgs.push(m),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
    }

    for msg in worker_msgs {
        match msg {
            WorkerToApp::Status(s) => ai.status_text = s,
            WorkerToApp::Iteration(cur, max) => ai.iter_progress = (cur, max),
            WorkerToApp::Log { kind, message } => {
                let ui_kind = match kind {
                    LogKind::Info => AiLogKind::Info,
                    LogKind::Assistant => AiLogKind::Assistant,
                    LogKind::ToolCall => AiLogKind::ToolCall,
                    LogKind::ToolResult => AiLogKind::ToolResult,
                    LogKind::Warning => AiLogKind::Warning,
                };
                ai.push_log(ui_kind, message);
            }
            WorkerToApp::ExecuteTool { call_id, call } => {
                handle_worker_tool_call(&mut commands, &mut ai, &mut p, call_id, call);
            }
            WorkerToApp::Finished { summary, usage } => {
                ai.running = false;
                ai.worker = None;
                if ai.lock_camera {
                    if let Some(snap) = ai.locked_camera_snapshot.take() {
                        snap.restore(&mut p.orbit, &mut p.ui_state);
                    }
                } else {
                    ai.locked_camera_snapshot = None;
                }
                ai.status_text = "Completed".to_string();
                ai.last_usage.add(usage);
                ai.push_log(AiLogKind::Info, format!("Done: {summary}"));
                // Capture an updated "After" viewport snapshot automatically for A/B compare.
                if ai.pending_capture.is_none() {
                    spawn_viewport_capture(
                        &mut commands,
                        &mut ai,
                        &p,
                        CapturePurpose::ManualAfterSnapshot,
                    );
                }
                notify(&mut p.ui_state, "AI Director finished look-dev adjustments.");
            }
            WorkerToApp::Failed(err) => {
                ai.running = false;
                ai.worker = None;
                if ai.lock_camera {
                    if let Some(snap) = ai.locked_camera_snapshot.take() {
                        snap.restore(&mut p.orbit, &mut p.ui_state);
                    }
                } else {
                    ai.locked_camera_snapshot = None;
                }
                ai.status_text = "Failed".to_string();
                ai.push_log(AiLogKind::Error, err.clone());
                notify(&mut p.ui_state, err);
            }
        }
    }

    if disconnected && ai.running {
        ai.running = false;
        ai.worker = None;
        if ai.lock_camera {
            if let Some(snap) = ai.locked_camera_snapshot.take() {
                snap.restore(&mut p.orbit, &mut p.ui_state);
            }
        } else {
            ai.locked_camera_snapshot = None;
        }
        ai.status_text = "Disconnected".to_string();
        ai.push_log(AiLogKind::Error, "AI worker thread stopped unexpectedly.");
    }
}

fn begin_director_run(
    commands: &mut Commands,
    ai: &mut AiDirectorState,
    p: &mut AiDirectorParams,
    goal: String,
) {
    let spec = ai.config.provider.spec();
    let store = WindowsCredentialStore;
    let secret = match store.load_secret(&cred_target(ai.config.provider)) {
        Ok(s) => s,
        Err(e) => {
            ai.push_log(AiLogKind::Error, e.clone());
            notify(&mut p.ui_state, e);
            return;
        }
    };
    if secret.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_none()
        && spec.auth_kind != arunika_ai::providers::AuthKind::OptionalApiKey
    {
        ai.settings_open = true;
        let msg = format!(
            "No credential saved for {}. Sign in via OAuth or save an API key in Settings.",
            spec.short_badge
        );
        ai.push_log(AiLogKind::Warning, msg.clone());
        notify(&mut p.ui_state, msg);
        return;
    }

    // Capture full Undo Checkpoint + material Image handles.
    let mut mat_handles = HashMap::new();
    for entry in &p.model_mats.0 {
        mat_handles.insert(
            entry.name.clone(),
            MatHandlesSnapshot {
                base_tex: entry.base_tex.clone(),
                base_has_alpha: entry.base_has_alpha,
                normal_tex: entry.normal_tex.clone(),
                normal_src_tex: entry.normal_src_tex.clone(),
                occlusion_tex: entry.occlusion_tex.clone(),
                occlusion_src_tex: entry.occlusion_src_tex.clone(),
                metal_rough_tex: entry.metal_rough_tex.clone(),
                metal_src_tex: entry.metal_src_tex.clone(),
                rough_src_tex: entry.rough_src_tex.clone(),
                depth_tex: entry.depth_tex.clone(),
            },
        );
    }
    ai.checkpoint = Some(AiCheckpoint {
        project: project::collect(&p.model_path.0, &p.sun, &p.ui_state, &p.orbit, &p.model_mats.0),
        mat_handles,
        engine: p.pt_job.engine,
        spp_override: p.pt_job.spp_override,
        max_bounces: p.pt_job.max_bounces,
        template_flow_speed: p.ui_state.template_flow_speed.clone(),
        captured_at_label: format!(
            "before '{}'",
            goal.trim().chars().take(28).collect::<String>()
        ),
    });

    ai.sanitizer = PrivacySanitizer::new(ai.config.mask_paths);
    ai.locked_camera_snapshot = ai
        .lock_camera
        .then(|| CameraLockSnapshot::capture(&p.orbit, &p.ui_state));
    ai.before_preview = None;
    ai.after_preview = None;
    ai.pending_render_approval = None;
    ai.logs.clear();
    ai.running = true;
    ai.iter_progress = (0, ai.config.max_iterations);
    ai.status_text = "Capturing initial viewport frame...".to_string();
    ai.push_log(
        AiLogKind::Info,
        format!(
            "Checkpoint saved. Starting {} ({}) — goal: {}",
            spec.short_badge,
            ai.config.active_model(),
            goal.trim()
        ),
    );
    ai.push_log(
        AiLogKind::Info,
        "Sent Arunika Render intro, Scene Brief, viewport raycast anchors & tool guide (12 tools).".to_string(),
    );

    let (viewport_probe, visible_mat_hits) = build_viewport_probe(ai, p);
    let mut ranked = ranked_material_indices(&p.model_mats.0, &p.meshes);
    ranked.sort_by(|a, b| {
        let ha = visible_mat_hits.get(&a.0).copied().unwrap_or(0);
        let hb = visible_mat_hits.get(&b.0).copied().unwrap_or(0);
        hb.cmp(&ha)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mat_brief_limit = if ai.config.budget_mode { 16 } else { 24 };
    let top_materials_brief: Vec<Value> = ranked
        .iter()
        .take(mat_brief_limit)
        .map(|&(idx, tris)| {
            let m = &p.model_mats.0[idx];
            let safe_name = ai.sanitizer.register_material(&m.name);
            let category = infer_surface_hint(m);
            let spatial = material_spatial_bounds(m, &p.meshes);
            let zone = spatial
                .map(|(lo, hi)| classify_placement_zone(lo[1], hi[1], p.info.bounds_min[1], p.info.bounds_max[1]))
                .unwrap_or("unknown");
            let y_range = spatial.map(|(lo, hi)| [round2(lo[1]), round2(hi[1])]);
            let mut item = json!({
                "name": safe_name,
                "tris": tris,
                "category": category,
                "hex": rgb_to_hex(m.albedo),
                "has_tex": m.base_tex.is_some(),
                "zone": zone,
                "rough": round2(m.roughness),
                "metal": round2(m.metallic),
                "trans": round2(m.transmission),
                "opacity": round2(m.opacity),
                "cast_shadow": m.cast_shadow,
                "emissive": m.emissive,
            });
            if let Some(obj) = item.as_object_mut() {
                if let Some(yr) = y_range {
                    obj.insert("y_range_m".to_string(), json!(yr));
                }
                if m.emissive {
                    obj.insert("emissive_intensity".to_string(), json!(round2(m.emissive_intensity)));
                }
                if !m.template.is_empty() && m.template != "Custom" {
                    obj.insert("template".to_string(), json!(m.template));
                }
            }
            item
        })
        .collect();
    let lights_brief: Vec<Value> = p
        .ui_state
        .added_lights
        .iter()
        .take(16)
        .map(|l| {
            let safe_name = ai.sanitizer.register_light(&l.state.name);
            json!({
                "name": safe_name,
                "kind": format!("{:?}", l.state.kind),
                "pos": l.state.position,
                "lumens": l.state.intensity,
                "kelvin": l.state.temperature_kelvin,
                "on": l.state.on,
            })
        })
        .collect();
    let eye = p.orbit.position();
    let scene_intel = compute_scene_context_intel(
        p.info.bounds_min,
        p.info.bounds_max,
        [eye.x, eye.y, eye.z],
        [p.orbit.target.x, p.orbit.target.y, p.orbit.target.z],
    );
    let scene_brief = json!({
        "bounds_min_m": p.info.bounds_min,
        "bounds_max_m": p.info.bounds_max,
        "triangles": p.info.triangles,
        "total_materials": p.model_mats.0.len(),
        "scene_intel": scene_intel,
        "environment": {
            "sky": format!("{:?}", p.ui_state.sky_mode),
            "sun_el_deg": p.sun.elevation_deg,
            "sun_az_deg": p.sun.azimuth_deg,
            "sun_intensity": p.sun.intensity,
            "sun_kelvin": p.sun.temperature_kelvin,
            "exposure_ev": p.ui_state.exposure_ev,
            "auto_exposure": p.ui_state.auto_exposure,
            "bounce_gi": p.ui_state.bounce_gi,
            "shadow_brightness": p.ui_state.shadow_brightness,
        },
        "post_fx": {
            "tonemapping": project::tonemapping_name(p.ui_state.tonemapping),
            "bloom_intensity": round2(p.ui_state.bloom_intensity),
            "ssao_enabled": p.ui_state.ssao_enabled,
            "grade_enabled": p.ui_state.grade_enabled,
            "grade_contrast": round2(p.ui_state.grade_contrast),
            "grade_saturation": round2(p.ui_state.grade_saturation),
        },
        "render": {
            "engine": p.pt_job.engine.label(),
            "quality": p.ui_state.render_quality.name(),
            "resolution": crate::arunika_ui::render_resolution_name(p.ui_state.render_resolution),
        },
        "camera": current_camera_json(&p.orbit, &p.ui_state),
        "camera_locked": ai.lock_camera,
        "viewport_probe": viewport_probe,
        "top_materials_by_tris": top_materials_brief,
        "lights": lights_brief,
    });

    let enriched_goal = format!(
        "[Pre-Loaded Scene Brief]\n{}\n\nUser goal:\n{}",
        scene_brief,
        goal.trim()
    );

    if p.win_q.single().is_ok() {
        spawn_viewport_capture(
            commands,
            ai,
            p,
            CapturePurpose::InitialBeforeForSession { user_goal: enriched_goal },
        );
    } else {
        spawn_worker_thread(ai, secret, enriched_goal, None);
    }
}

fn spawn_worker_thread(
    ai: &mut AiDirectorState,
    secret: Option<String>,
    goal: String,
    initial_preview: Option<(ImageAttachment, Value)>,
) {
    let cfg = ai.config.clone();
    let active_id = cfg.active_model().to_string();
    let scanned_entry = ai
        .scanned_models
        .get(&cfg.provider)
        .and_then(|list| list.iter().find(|m| m.id == active_id));
    let model_supports_native_tools = scanned_entry
        .map(|m| m.supports_tools)
        .unwrap_or_else(|| {
            let m = active_id.to_ascii_lowercase();
            !m.contains("qwen2.5-vl") && !m.contains("llama-3.2") && !m.contains("pixtral-12b")
        });
    let model_supports_vision = scanned_entry.map(|m| m.supports_vision);

    let mut fallback_free_models: Vec<(String, bool, bool)> = ai
        .scanned_models
        .get(&cfg.provider)
        .map(|list| {
            list.iter()
                .filter(|m| m.is_free && m.supports_vision && m.id != active_id)
                .take(4)
                .map(|m| (m.id.clone(), m.supports_vision, m.supports_tools))
                .collect()
        })
        .unwrap_or_default();
    if cfg.provider == ProviderId::OpenRouter
        && active_id != "openrouter/free"
        && !fallback_free_models
            .iter()
            .any(|(id, _, _)| id == "openrouter/free")
    {
        fallback_free_models.push(("openrouter/free".to_string(), true, true));
    }

    let (w_tx, w_rx) = mpsc::channel();
    let (a_tx, a_rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    ai.worker = Some(ActiveWorkerRun {
        rx_from_worker: Mutex::new(w_rx),
        tx_to_worker: a_tx,
        cancel,
    });
    std::thread::spawn(move || {
        run_director_session_with_options(
            cfg,
            secret,
            goal,
            initial_preview,
            SessionOptions {
                model_supports_native_tools,
                model_supports_vision,
                fallback_free_models,
            },
            &w_tx,
            &a_rx,
            &c2,
        );
    });
}

fn crop_rect_for_safe_viewport(win: &Window, safe: egui::Rect) -> Option<[u32; 4]> {
    let sf = win.scale_factor().max(1.0);
    let phys_w = win.physical_width().max(1);
    let phys_h = win.physical_height().max(1);
    if !safe.is_positive() || safe.width() < 64.0 || safe.height() < 64.0 {
        return Some([0, 0, phys_w, phys_h]);
    }
    let x = ((safe.left() * sf).round().max(0.0) as u32).min(phys_w.saturating_sub(1));
    let y = ((safe.top() * sf).round().max(0.0) as u32).min(phys_h.saturating_sub(1));
    let w = ((safe.width() * sf).round().max(16.0) as u32).min(phys_w.saturating_sub(x));
    let h = ((safe.height() * sf).round().max(16.0) as u32).min(phys_h.saturating_sub(y));
    Some([x, y, w.max(1), h.max(1)])
}

fn spawn_viewport_capture(
    _commands: &mut Commands,
    ai: &mut AiDirectorState,
    _p: &AiDirectorParams,
    purpose: CapturePurpose,
) {
    // Hide floating AI / HDR Compare overlays for 2 frames so captures show pure 3D viewport imagery.
    ai.hide_overlays_for_capture = true;
    ai.queued_capture = Some((2, purpose));
}

fn tick_queued_capture(
    commands: &mut Commands,
    ai: &mut AiDirectorState,
    p: &AiDirectorParams,
) {
    if ai.pending_capture.is_some() {
        return;
    }
    let Some((frames_left, purpose)) = ai.queued_capture.take() else {
        return;
    };
    if frames_left > 0 {
        ai.hide_overlays_for_capture = true;
        ai.queued_capture = Some((frames_left - 1, purpose));
        return;
    }
    let crop_rect_px = p
        .win_q
        .single()
        .ok()
        .and_then(|w| crop_rect_for_safe_viewport(w, p.ui_state.safe_viewport_rect));
    let (tx, rx) = mpsc::channel();
    commands
        .spawn(Screenshot::primary_window())
        .observe(move |captured: On<ScreenshotCaptured>| {
            let res = captured
                .image
                .clone()
                .try_into_dynamic()
                .map(|d| d.to_rgba8())
                .map_err(|e| format!("Viewport screenshot decode failed: {e:?}"));
            let _ = tx.send(res);
        });
    ai.pending_capture = Some(PendingViewportCapture {
        rx: Mutex::new(rx),
        started_at: Instant::now(),
        purpose,
        crop_rect_px,
    });
}

fn crop_and_analyze_preview(
    mut img: image::RgbaImage,
    crop: Option<[u32; 4]>,
) -> (image::RgbaImage, PhotometricTelemetry) {
    if let Some([x, y, w, h]) = crop {
        if x + w <= img.width() && y + h <= img.height() && w >= 16 && h >= 16 {
            img = image::imageops::crop_imm(&img, x, y, w, h).to_image();
        }
    }
    let telemetry = analyze_rgba_image(&img);
    (img, telemetry)
}

fn poll_pending_capture(ai: &mut AiDirectorState, p: &mut AiDirectorParams) {
    let poll = ai.pending_capture.as_ref().and_then(|cap| {
        if cap.started_at.elapsed() > Duration::from_secs(6) {
            return Some(Err("Timed out capturing viewport preview.".to_string()));
        }
        let rx = cap.rx.lock().ok()?;
        match rx.try_recv() {
            Ok(res) => Some(res),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err("Screenshot observer channel closed.".to_string()))
            }
        }
    });
    let Some(res) = poll else {
        return;
    };
    let cap = ai.pending_capture.take().unwrap();
    ai.hide_overlays_for_capture = false;
    let processed = res.map(|raw| crop_and_analyze_preview(raw, cap.crop_rect_px));

    let compact_preview = ai.config.budget_mode
        || is_free_model_id(
            ai.config.provider,
            ai.config.active_model(),
            &ai.config.custom_endpoint,
        );
    let (preview_max_dim, preview_quality) = if compact_preview { (640, 76) } else { (896, 84) };

    match cap.purpose {
        CapturePurpose::InitialBeforeForSession { mut user_goal } => {
            let mut captured_tel: Option<PhotometricTelemetry> = None;
            let initial_preview = match processed {
                Ok((img, tel)) => {
                    ai.before_preview = Some(img.clone());
                    ai.after_preview = Some(img.clone());
                    ai.preview_pair_generation = ai.preview_pair_generation.wrapping_add(1);
                    captured_tel = Some(tel.clone());
                    let tel_val = serde_json::to_value(&tel).unwrap_or_else(|_| json!({}));
                    match encode_image_jpeg_base64(&img, preview_max_dim, preview_quality) {
                        Ok(b64) => Some((
                            ImageAttachment {
                                label: "Initial viewport preview".to_string(),
                                mime_type: "image/jpeg".to_string(),
                                base64_data: b64,
                            },
                            tel_val,
                        )),
                        Err(_) => None,
                    }
                }
                Err(e) => {
                    ai.push_log(AiLogKind::Warning, format!("Initial capture skipped: {e}"));
                    None
                }
            };
            let eye = p.orbit.position();
            let intel = compute_scene_context_intel(
                p.info.bounds_min,
                p.info.bounds_max,
                [eye.x, eye.y, eye.z],
                [p.orbit.target.x, p.orbit.target.y, p.orbit.target.z],
            );
            let space_type = intel
                .get("scene_space_type")
                .and_then(|s| s.as_str())
                .unwrap_or("exterior");
            let emissive_aliases: Vec<String> = p
                .model_mats
                .0
                .iter()
                .filter(|m| m.emissive && m.emissive_intensity > 0.1)
                .take(4)
                .map(|m| ai.sanitizer.register_material(&m.name))
                .collect();
            let flat_pbr_count = p
                .model_mats
                .0
                .iter()
                .filter(|m| !m.user_edited && (m.roughness - 0.5).abs() < 0.03 && m.metallic < 0.05)
                .count();
            let diags = build_scene_diagnostics(
                captured_tel.as_ref(),
                space_type,
                p.ui_state.added_lights.len(),
                &emissive_aliases,
                flat_pbr_count,
                p.orbit.pitch.to_degrees(),
                p.ui_state.display_mode == DisplayMode::TwoPoint,
                ai.lock_camera,
            );
            if !diags.is_empty() {
                user_goal.push_str("\n\n[Automatic Visual Diagnostics]\n");
                for d in diags {
                    user_goal.push_str("- ");
                    user_goal.push_str(&d);
                    user_goal.push('\n');
                }
            }
            let secret = WindowsCredentialStore
                .load_secret(&cred_target(ai.config.provider))
                .ok()
                .flatten();
            spawn_worker_thread(ai, secret, user_goal, initial_preview);
        }
        CapturePurpose::WorkerPreviewTool {
            call_id,
            include_swatch_hint,
        } => {
            let (json_result, images) = match processed {
                Ok((img, tel)) => {
                    ai.after_preview = Some(img.clone());
                    if ai.before_preview.is_none() {
                        ai.before_preview = Some(img.clone());
                    }
                    ai.preview_pair_generation = ai.preview_pair_generation.wrapping_add(1);
                    let mut imgs = Vec::new();
                    if let Ok(b64) = encode_image_jpeg_base64(&img, preview_max_dim, preview_quality) {
                        imgs.push(ImageAttachment {
                            label: "Current viewport preview".to_string(),
                            mime_type: "image/jpeg".to_string(),
                            base64_data: b64,
                        });
                    }
                    let res_json = json!({
                        "telemetry": tel,
                        "camera": current_camera_json(&p.orbit, &p.ui_state),
                        "camera_locked": ai.lock_camera,
                        "swatch_hint": if include_swatch_hint { "Call capture_material_swatches next to visually identify materials." } else { "" },
                    });
                    (res_json, imgs)
                }
                Err(e) => (json!({"error": e}), Vec::new()),
            };
            if let Some(w) = ai.worker.as_ref() {
                let _ = w.tx_to_worker.send(AppToWorker::ToolResult {
                    call_id,
                    json_result,
                    images,
                });
            }
        }
        CapturePurpose::ManualAfterSnapshot => {
            if let Ok((img, _)) = processed {
                ai.after_preview = Some(img);
                ai.preview_pair_generation = ai.preview_pair_generation.wrapping_add(1);
            }
        }
    }
}

fn handle_worker_tool_call(
    commands: &mut Commands,
    ai: &mut AiDirectorState,
    p: &mut AiDirectorParams,
    call_id: String,
    call: AiToolCall,
) {
    match call {
        AiToolCall::CapturePreview { include_swatch_hint } => {
            if p.win_q.single().is_ok() {
                spawn_viewport_capture(
                    commands,
                    ai,
                    p,
                    CapturePurpose::WorkerPreviewTool {
                        call_id,
                        include_swatch_hint,
                    },
                );
            } else {
                let _ = ai.worker.as_ref().map(|w| {
                    w.tx_to_worker.send(AppToWorker::ToolResult {
                        call_id,
                        json_result: json!({"error": "No primary window available for preview capture."}),
                        images: Vec::new(),
                    })
                });
            }
        }
        other => {
            let (json_result, images) = execute_sync_tool(commands, ai, p, other);
            if ai.lock_camera {
                if let Some(snap) = ai.locked_camera_snapshot.as_ref() {
                    snap.restore(&mut p.orbit, &mut p.ui_state);
                }
            }
            if let Some(w) = ai.worker.as_ref() {
                let _ = w.tx_to_worker.send(AppToWorker::ToolResult {
                    call_id,
                    json_result,
                    images,
                });
            }
        }
    }
}

fn execute_sync_tool(
    commands: &mut Commands,
    ai: &mut AiDirectorState,
    p: &mut AiDirectorParams,
    call: AiToolCall,
) -> (Value, Vec<ImageAttachment>) {
    match call {
        AiToolCall::GetSceneSummary => (build_scene_summary(ai, p), Vec::new()),
        AiToolCall::CaptureMaterialSwatches { max_materials } => build_swatches_result(ai, p, max_materials),
        AiToolCall::BatchUpdateMaterials { updates } => (apply_material_patches(ai, p, &updates), Vec::new()),
        AiToolCall::ManageLights { ops } => (apply_light_ops(commands, ai, p, &ops), Vec::new()),
        AiToolCall::SetEnvironment(patch) => (apply_environment_patch(p, &patch), Vec::new()),
        AiToolCall::SetCamera(patch) => (apply_camera_patch(ai, p, &patch), Vec::new()),
        AiToolCall::ManageViews(op) => (apply_view_op(ai, p, &op), Vec::new()),
        AiToolCall::SetPostFx(patch) => (apply_post_fx_patch(p, &patch), Vec::new()),
        AiToolCall::ConfigureAndRender(patch) => (apply_render_patch(ai, p, &patch), Vec::new()),
        AiToolCall::ManageScene(op) => (apply_scene_op(ai, p, &op), Vec::new()),
        AiToolCall::CapturePreview { .. } => (json!({"error": "Handled asynchronously"}), Vec::new()),
    }
}

fn current_camera_json(orbit: &OrbitState, ui: &UiState) -> Value {
    let eye = orbit.position();
    json!({
        "eye_m": [eye.x, eye.y, eye.z],
        "target_m": [orbit.target.x, orbit.target.y, orbit.target.z],
        "distance_m": orbit.distance,
        "yaw_deg": orbit.yaw.to_degrees(),
        "pitch_deg": orbit.pitch.to_degrees(),
        "fov_h_deg": ui.fov_h_deg,
        "focal_mm": ui.focal_mm,
        "display_mode": project::display_mode_name(ui.display_mode),
        "vertical_shift": ui.vertical_shift,
    })
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

pub(crate) fn rgb_to_hex(rgb: [f32; 3]) -> String {
    let r = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{r:02x}{g:02x}{:02x}", b)
}

pub(crate) fn material_spatial_bounds(
    entry: &MatEntry,
    meshes: &Assets<Mesh>,
) -> Option<([f32; 3], [f32; 3])> {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut found = false;
    for part in &entry.parts {
        let Some(mesh) = meshes.get(&part.mesh) else {
            continue;
        };
        let Some(VertexAttributeValues::Float32x3(pts)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            continue;
        };
        for p in pts {
            found = true;
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p[axis]);
                hi[axis] = hi[axis].max(p[axis]);
            }
        }
    }
    if found { Some((lo, hi)) } else { None }
}

pub(crate) fn classify_placement_zone(
    mat_y_min: f32,
    mat_y_max: f32,
    scene_y_min: f32,
    scene_y_max: f32,
) -> &'static str {
    let span = (scene_y_max - scene_y_min).max(0.2);
    let b = ((mat_y_min - scene_y_min) / span).clamp(0.0, 1.0);
    let t = ((mat_y_max - scene_y_min) / span).clamp(0.0, 1.0);
    if b <= 0.12 && t >= 0.82 {
        "full_height_structure"
    } else if t <= 0.18 {
        "floor_level"
    } else if b >= 0.72 {
        "ceiling_or_roof"
    } else if b <= 0.35 && t <= 0.55 {
        "lower_furniture_or_counter"
    } else {
        "wall_or_mid_height"
    }
}

pub(crate) fn compute_scene_context_intel(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    eye: [f32; 3],
    target: [f32; 3],
) -> Value {
    let w = (bounds_max[0] - bounds_min[0]).max(0.0);
    let h = (bounds_max[1] - bounds_min[1]).max(0.0);
    let d = (bounds_max[2] - bounds_min[2]).max(0.0);
    let center_x = (bounds_min[0] + bounds_max[0]) * 0.5;
    let center_z = (bounds_min[2] + bounds_max[2]) * 0.5;

    let camera_inside_bounds = eye[0] >= bounds_min[0] + 0.1
        && eye[0] <= bounds_max[0] - 0.1
        && eye[2] >= bounds_min[2] + 0.1
        && eye[2] <= bounds_max[2] - 0.1
        && eye[1] >= bounds_min[1] - 0.25
        && eye[1] <= bounds_max[1] + 0.25;
    let target_inside = target[0] >= bounds_min[0]
        && target[0] <= bounds_max[0]
        && target[2] >= bounds_min[2]
        && target[2] <= bounds_max[2];
    let horiz_dist = (eye[0] - target[0]).hypot(eye[2] - target[2]);
    let likely_interior = camera_inside_bounds
        || (target_inside && horiz_dist < w.max(d) * 1.15 && eye[1] <= bounds_max[1] * 0.92);
    let space_type = if likely_interior { "interior" } else { "exterior" };

    let margin_top = (h * 0.08).clamp(0.15, 0.45);
    let ceiling_y = (bounds_max[1] - margin_top)
        .max(bounds_min[1] + h.min(2.2))
        .min(bounds_max[1]);
    let clamp_x = |x: f32| {
        if w > 0.6 {
            x.clamp(bounds_min[0] + 0.3, bounds_max[0] - 0.3)
        } else {
            center_x
        }
    };
    let clamp_z = |z: f32| {
        if d > 0.6 {
            z.clamp(bounds_min[2] + 0.3, bounds_max[2] - 0.3)
        } else {
            center_z
        }
    };
    let key_x = clamp_x((eye[0] + target[0]) * 0.5);
    let key_z = clamp_z((eye[2] + target[2]) * 0.5);
    let workplane_y = (bounds_min[1] + 0.85).min(bounds_max[1]);

    json!({
        "dimensions_m": [round2(w), round2(h), round2(d)],
        "ground_y_m": round2(bounds_min[1]),
        "ceiling_or_roof_y_m": round2(ceiling_y),
        "camera_inside_bounds": camera_inside_bounds,
        "scene_space_type": space_type,
        "camera_height_above_ground_m": round2((eye[1] - bounds_min[1]).max(0.0)),
        "suggested_light_anchors": {
            "ceiling_center": [round2(center_x), round2(ceiling_y), round2(center_z)],
            "above_camera_target": [round2(clamp_x(target[0])), round2(ceiling_y), round2(clamp_z(target[2]))],
            "target_workplane": [round2(target[0]), round2(workplane_y), round2(target[2])],
            "key_fill_front": [round2(key_x), round2((eye[1] + 0.65).min(ceiling_y)), round2(key_z)],
        },
    })
}

pub(crate) fn clamp_point_in_frustum(
    pos: Vec3,
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    tan_half_x: f32,
    tan_half_y: f32,
    min_dist: f32,
    max_dist: f32,
) -> (Vec3, bool) {
    let rel = pos - eye;
    let raw_d = rel.dot(forward);
    let raw_x = rel.dot(right);
    let raw_y = rel.dot(up);
    let d = raw_d.clamp(min_dist, max_dist.max(min_dist + 0.5));
    let lim_x = d * tan_half_x * 0.90;
    let lim_y = d * tan_half_y * 0.90;
    let x = raw_x.clamp(-lim_x, lim_x);
    let y = raw_y.clamp(-lim_y, lim_y);
    let changed = (d - raw_d).abs() > 1e-3 || (x - raw_x).abs() > 1e-3 || (y - raw_y).abs() > 1e-3;
    (eye + forward * d + right * x + up * y, changed)
}

fn active_viewport_rect_logical(p: &AiDirectorParams) -> egui::Rect {
    let r = p.ui_state.safe_viewport_rect;
    if r.is_positive() && r.width() >= 64.0 && r.height() >= 64.0 {
        return r;
    }
    if let Ok(win) = p.win_q.single() {
        return egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(win.width().max(64.0), win.height().max(64.0)),
        );
    }
    egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1280.0, 720.0))
}

fn viewport_uv_to_ray(uv: [f32; 2], p: &AiDirectorParams) -> Option<Ray3d> {
    let (camera, cam_tf) = p.vp_q.cam_q.single().ok()?;
    let rect = active_viewport_rect_logical(p);
    let px = rect.left() + uv[0].clamp(0.02, 0.98) * rect.width();
    let py = rect.top() + uv[1].clamp(0.02, 0.98) * rect.height();
    camera.viewport_to_world(cam_tf, Vec2::new(px, py)).ok()
}

fn ray_mesh_hit_pos_normal(
    mesh: &Mesh,
    model_to_world: Mat4,
    ray: Ray3d,
) -> Option<(f32, Vec3, Vec3)> {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let dir = ray.direction.as_vec3();
    let mut best: Option<(f32, Vec3, Vec3)> = None;
    let mut test_tri = |i0: usize, i1: usize, i2: usize| {
        if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() {
            return;
        }
        let a = model_to_world.transform_point3(Vec3::from(pos[i0]));
        let b = model_to_world.transform_point3(Vec3::from(pos[i1]));
        let c = model_to_world.transform_point3(Vec3::from(pos[i2]));
        if let Some(t) = crate::ray_triangle_hit(ray.origin, dir, a, b, c) {
            let mut n = (b - a).cross(c - a);
            if n.length_squared() < 1e-12 {
                return;
            }
            n = n.normalize();
            if n.dot(dir) > 0.0 {
                n = -n;
            }
            if best.map_or(true, |(bt, _, _)| t < bt) {
                best = Some((t, ray.origin + dir * t, n));
            }
        }
    };
    match mesh.indices() {
        Some(bevy::mesh::Indices::U32(idx)) => {
            for tri in idx.chunks_exact(3) {
                test_tri(tri[0] as usize, tri[1] as usize, tri[2] as usize);
            }
        }
        Some(bevy::mesh::Indices::U16(idx)) => {
            for tri in idx.chunks_exact(3) {
                test_tri(tri[0] as usize, tri[1] as usize, tri[2] as usize);
            }
        }
        None => {
            for i in (0..pos.len()).step_by(3) {
                if i + 2 < pos.len() {
                    test_tri(i, i + 1, i + 2);
                }
            }
        }
    }
    best
}

fn pick_model_surface_with_mat(
    ray: Ray3d,
    p: &mut AiDirectorParams,
) -> Option<(f32, Vec3, Vec3, usize, String)> {
    let mut best: Option<(f32, Vec3, Vec3, usize, String)> = None;
    let Some(cache) = p.bvh_cache.as_deref_mut() else {
        for (mat_idx, entry) in p.model_mats.0.iter().enumerate() {
            for part in &entry.parts {
                if !p
                    .vp_q
                    .vis_q
                    .get(part.entity)
                    .map_or(true, |v| *v != Visibility::Hidden)
                {
                    continue;
                }
                let Some(mesh) = p.meshes.get(&part.mesh) else {
                    continue;
                };
                let m = p
                    .vp_q
                    .gt_q
                    .get(part.entity)
                    .map_or(Mat4::IDENTITY, |g| g.to_matrix());
                let Some((t, hit_pos, normal)) = ray_mesh_hit_pos_normal(mesh, m, ray) else {
                    continue;
                };
                if best.as_ref().map_or(true, |b| t < b.0) {
                    best = Some((t, hit_pos, normal, mat_idx, entry.name.clone()));
                }
            }
        }
        return best;
    };
    let dir = ray.direction.as_vec3();
    for (mat_idx, entry) in p.model_mats.0.iter().enumerate() {
        for part in &entry.parts {
            if !p
                .vp_q
                .vis_q
                .get(part.entity)
                .map_or(true, |v| *v != Visibility::Hidden)
            {
                continue;
            }
            let Some(mesh) = p.meshes.get(&part.mesh) else {
                continue;
            };
            let Some(VertexAttributeValues::Float32x3(pos)) =
                mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                continue;
            };
            let Some(bvh) = cache.get_or_build(part.mesh.id(), mesh) else {
                continue;
            };
            let m = p
                .vp_q
                .gt_q
                .get(part.entity)
                .map_or(Mat4::IDENTITY, |g| g.to_matrix());
            if m.determinant().abs() < 1e-12 {
                continue;
            }
            let inv_m = m.inverse();
            let lo = inv_m.transform_point3(ray.origin);
            let ld = inv_m.transform_vector3(dir);
            if ld.length_squared() < 1e-12 {
                continue;
            }
            let best_t = best.as_ref().map_or(f32::INFINITY, |b| b.0);
            if let Some((t, local_n, _)) = bvh.intersect_nearest(pos, lo, ld, best_t, false) {
                if best.as_ref().map_or(true, |b| t < b.0) {
                    let mut n = inv_m.transpose().transform_vector3(local_n);
                    if n.length_squared() < 1e-12 {
                        continue;
                    }
                    n = n.normalize();
                    if n.dot(dir) > 0.0 {
                        n = -n;
                    }
                    best = Some((t, ray.origin + dir * t, n, mat_idx, entry.name.clone()));
                }
            }
        }
    }
    best
}

fn resolve_screen_uv_hit(
    uv: [f32; 2],
    p: &mut AiDirectorParams,
) -> Option<(Vec3, Vec3, Option<(usize, String)>)> {
    let ray = viewport_uv_to_ray(uv, p)?;
    let model_hit = pick_model_surface_with_mat(ray, p);
    let ground_hit = crate::ray_ground_hit(&p.meshes, &p.vp_q.ground_q, ray);
    match (model_hit, ground_hit) {
        (Some((mt, mp, mn, idx, mname)), Some((gt, gp))) => {
            if mt <= gt {
                Some((mp, mn, Some((idx, mname))))
            } else {
                Some((gp, Vec3::Y, None))
            }
        }
        (Some((_, mp, mn, idx, mname)), None) => Some((mp, mn, Some((idx, mname)))),
        (None, Some((_, gp))) => Some((gp, Vec3::Y, None)),
        (None, None) => None,
    }
}

fn clamp_world_point_to_viewport(pos: Vec3, p: &AiDirectorParams) -> (Vec3, bool) {
    let rect = active_viewport_rect_logical(p);
    let aspect = (rect.width() / rect.height().max(1.0)).clamp(0.4, 3.0);
    let half_x = (p.ui_state.fov_h_deg.clamp(15.0, 120.0).to_radians() * 0.5).tan();
    let half_y = (half_x / aspect).max(0.15);
    let (eye, forward, right, up) = if let Ok((_, cam_tf)) = p.vp_q.cam_q.single() {
        let e = cam_tf.translation();
        let f = (cam_tf.rotation() * Vec3::NEG_Z).normalize_or_zero();
        let r = (cam_tf.rotation() * Vec3::X).normalize_or_zero();
        let u = (cam_tf.rotation() * Vec3::Y).normalize_or_zero();
        (e, f, r, u)
    } else {
        let e = p.orbit.position();
        let f = (p.orbit.target - e).normalize_or_zero();
        let r = f.cross(Vec3::Y).normalize_or_zero();
        let u = r.cross(f).normalize_or_zero();
        (e, f, r, u)
    };
    let span = (Vec3::from_array(p.info.bounds_max) - Vec3::from_array(p.info.bounds_min))
        .length()
        .max(12.0);
    let max_dist = (p.orbit.distance * 2.5).max(span * 1.6).clamp(10.0, 200.0);
    clamp_point_in_frustum(pos, eye, forward, right, up, half_x, half_y, 0.6, max_dist)
}

fn classify_anchor_role(normal: Vec3, y: f32, floor_y: f32, is_ground: bool) -> &'static str {
    if is_ground {
        "ground"
    } else if normal.y < -0.65 {
        "ceiling"
    } else if normal.y > 0.72 {
        if (y - floor_y).abs() <= 0.35 {
            "floor"
        } else {
            "table_or_surface"
        }
    } else {
        "wall"
    }
}

fn build_viewport_probe(ai: &mut AiDirectorState, p: &mut AiDirectorParams) -> (Value, HashMap<usize, usize>) {
    let mut hit_counts: HashMap<usize, usize> = HashMap::new();
    let mut raw_hits: Vec<([f32; 2], Vec3, Vec3, Option<String>, f32)> = Vec::new();
    let eye = p.orbit.position();
    let mut vmin = Vec3::splat(f32::INFINITY);
    let mut vmax = Vec3::splat(f32::NEG_INFINITY);
    let mut floor_y: Option<f32> = None;
    let mut ceiling_y: Option<f32> = None;

    for row in 0..5 {
        let v = 0.14 + (row as f32) * (0.72 / 4.0);
        for col in 0..7 {
            let u = 0.12 + (col as f32) * (0.76 / 6.0);
            let Some((pos, normal, mat_opt)) = resolve_screen_uv_hit([u, v], p) else {
                continue;
            };
            vmin = vmin.min(pos);
            vmax = vmax.max(pos);
            let mat_alias = mat_opt.map(|(idx, name)| {
                *hit_counts.entry(idx).or_insert(0) += 1;
                ai.sanitizer.register_material(&name)
            });
            if normal.y > 0.72 {
                floor_y = Some(floor_y.map_or(pos.y, |fy| fy.min(pos.y)));
            } else if normal.y < -0.65 {
                ceiling_y = Some(ceiling_y.map_or(pos.y, |cy| cy.max(pos.y)));
            }
            raw_hits.push(([u, v], pos, normal, mat_alias, eye.distance(pos)));
        }
    }

    let ref_floor_y = floor_y.unwrap_or(p.info.bounds_min[1]);
    let mut anchors: Vec<Value> = Vec::new();
    let mut kept_positions: Vec<Vec3> = Vec::new();
    for (uv, pos, normal, mat_alias, dist) in raw_hits {
        if kept_positions.iter().any(|k| k.distance(pos) < 0.75) {
            continue;
        }
        kept_positions.push(pos);
        let role = classify_anchor_role(normal, pos.y, ref_floor_y, mat_alias.is_none());
        let mut obj = json!({
            "screen_uv": [round2(uv[0]), round2(uv[1])],
            "world_pos_m": [round2(pos.x), round2(pos.y), round2(pos.z)],
            "normal": [round2(normal.x), round2(normal.y), round2(normal.z)],
            "role": role,
            "dist_m": round2(dist),
        });
        if let Some(m) = mat_alias {
            obj.as_object_mut()
                .unwrap()
                .insert("material".to_string(), json!(m));
        }
        anchors.push(obj);
        if anchors.len() >= 16 {
            break;
        }
    }

    let forward = (p.orbit.target - eye).normalize_or_zero();
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let mut probe = json!({
        "coordinate_system": {
            "axes": "+X right, +Y up (meters), +Z south",
            "eye_m": [round2(eye.x), round2(eye.y), round2(eye.z)],
            "target_m": [round2(p.orbit.target.x), round2(p.orbit.target.y), round2(p.orbit.target.z)],
            "forward": [round2(forward.x), round2(forward.y), round2(forward.z)],
            "right": [round2(right.x), round2(right.y), round2(right.z)],
            "up": [round2(up.x), round2(up.y), round2(up.z)],
            "camera_locked": ai.lock_camera,
        },
        "viewport_surface_anchors": anchors,
    });
    if vmin.x.is_finite() {
        let obj = probe.as_object_mut().unwrap();
        obj.insert(
            "visible_bounds_min_m".to_string(),
            json!([round2(vmin.x), round2(vmin.y), round2(vmin.z)]),
        );
        obj.insert(
            "visible_bounds_max_m".to_string(),
            json!([round2(vmax.x), round2(vmax.y), round2(vmax.z)]),
        );
        if let Some(fy) = floor_y {
            obj.insert("visible_floor_y_m".to_string(), json!(round2(fy)));
        }
        if let Some(cy) = ceiling_y {
            obj.insert("visible_ceiling_y_m".to_string(), json!(round2(cy)));
        }
    }
    (probe, hit_counts)
}

pub(crate) fn build_scene_diagnostics(
    tel: Option<&PhotometricTelemetry>,
    space_type: &str,
    light_count: usize,
    emissive_aliases: &[String],
    flat_pbr_count: usize,
    pitch_deg: f32,
    is_two_point: bool,
    camera_locked: bool,
) -> Vec<String> {
    let mut cues = Vec::new();
    if let Some(t) = tel {
        if t.crushed_pct > 25.0 || t.p50_luma < 0.22 {
            cues.push(format!(
                "Frame is underexposed/dark (median luma {:.2}, crushed {:.1}%): raise exposure_ev, bounce_gi, or add warm 2800K-3200K key lights.",
                t.p50_luma, t.crushed_pct
            ));
        }
        if t.clipped_pct > 5.0 {
            cues.push(format!(
                "Highlights are clipping ({:.1}% pixels > 0.96): reduce exposure_ev slightly, soften sun/emissive intensity, or keep AgX tonemapping.",
                t.clipped_pct
            ));
        }
        if t.warm_cool_bias < -0.06 {
            cues.push(format!(
                "Overall frame leans cool/blue (warm_cool_bias {:.2}): add 2800K-3400K warm fill lights or warmer sun_kelvin.",
                t.warm_cool_bias
            ));
        } else if t.warm_cool_bias > 0.08 {
            cues.push(format!(
                "Overall frame leans strongly warm/amber (warm_cool_bias {:.2}): add neutral 4000K-5500K sky/fill balance.",
                t.warm_cool_bias
            ));
        }
    }
    if space_type == "interior" && light_count == 0 {
        cues.push(
            "Camera is inside an interior room with 0 artificial lights: place architectural Spot/Disc/Rect lights at scene_intel.suggested_light_anchors."
                .to_string(),
        );
    }
    if !emissive_aliases.is_empty() {
        cues.push(format!(
            "Active emissive surfaces ({}) may produce glare/noise over glossy floors; consider lowering emissive_intensity or using emissive_light_only: true plus physical Area/Strip lights.",
            emissive_aliases.join(", ")
        ));
    }
    if flat_pbr_count >= 3 {
        cues.push(format!(
            "{flat_pbr_count} materials still have uncalibrated default PBR (roughness ~0.50, metallic 0.0); calibrate top surfaces in batch_update_materials."
        ));
    }
    if !camera_locked && !is_two_point && pitch_deg.abs() > 4.0 {
        cues.push(format!(
            "Camera pitch is {:.1} deg in Perspective mode; consider TwoPoint display_mode for straight vertical edges.",
            pitch_deg
        ));
    }
    cues
}

fn material_tri_count(entry: &MatEntry, meshes: &Assets<Mesh>) -> usize {
    entry
        .parts
        .iter()
        .map(|part| {
            meshes
                .get(&part.mesh)
                .map(|m| {
                    m.indices()
                        .map(|idx| idx.len() / 3)
                        .unwrap_or_else(|| m.count_vertices() / 3)
                })
                .unwrap_or_else(|| part.uv_base.len() / 3)
        })
        .sum()
}

fn ranked_material_indices(mats: &[MatEntry], meshes: &Assets<Mesh>) -> Vec<(usize, usize)> {
    let mut ranked: Vec<(usize, usize)> = mats
        .iter()
        .enumerate()
        .map(|(i, m)| (i, material_tri_count(m, meshes)))
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

fn infer_surface_hint(entry: &MatEntry) -> &'static str {
    let lower = entry.name.to_ascii_lowercase();
    if entry.emissive {
        "emissive_fixture"
    } else if entry.transmission > 0.2
        || entry.opacity < 0.85
        || lower.contains("glass")
        || lower.contains("kaca")
    {
        "glass_glazing"
    } else if lower.contains("wood")
        || lower.contains("kayu")
        || lower.contains("oak")
        || lower.contains("walnut")
        || lower.contains("teak")
    {
        "wood_cabinetry"
    } else if lower.contains("floor")
        || lower.contains("lantai")
        || lower.contains("tile")
        || lower.contains("keramik")
        || lower.contains("paving")
    {
        "floor_tile"
    } else if lower.contains("marble")
        || lower.contains("granite")
        || lower.contains("stone")
        || lower.contains("concrete")
        || lower.contains("counter")
    {
        "stone_counter_or_concrete"
    } else if lower.contains("metal")
        || lower.contains("steel")
        || lower.contains("alu")
        || lower.contains("chrome")
        || lower.contains("brass")
        || entry.metallic > 0.6
    {
        "architectural_metal"
    } else if lower.contains("wall")
        || lower.contains("dinding")
        || lower.contains("plaster")
        || lower.contains("gypsum")
        || lower.contains("paint")
    {
        "wall_plaster"
    } else if lower.contains("roof") || lower.contains("atap") || lower.contains("ceiling") {
        "roof_or_ceiling"
    } else if lower.contains("leaf") || lower.contains("foliage") || lower.contains("daun") || entry.base_has_alpha {
        "foliage_or_cutout"
    } else {
        "architectural_surface"
    }
}

fn build_scene_summary(ai: &mut AiDirectorState, p: &mut AiDirectorParams) -> Value {
    let (viewport_probe, visible_mat_hits) = build_viewport_probe(ai, p);
    let mut ranked = ranked_material_indices(&p.model_mats.0, &p.meshes);
    ranked.sort_by(|a, b| {
        let ha = visible_mat_hits.get(&a.0).copied().unwrap_or(0);
        let hb = visible_mat_hits.get(&b.0).copied().unwrap_or(0);
        hb.cmp(&ha)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mats: Vec<Value> = ranked
        .iter()
        .take(40)
        .map(|&(idx, tris)| {
            let m = &p.model_mats.0[idx];
            let safe_name = ai.sanitizer.register_material(&m.name);
            let tex_ref = ai.sanitizer.sanitize_file_ref(m.base_map_path.as_deref());
            json!({
                "name": safe_name,
                "tris": tris,
                "category": infer_surface_hint(m),
                "albedo": m.albedo,
                "roughness": m.roughness,
                "metallic": m.metallic,
                "ior": m.ior,
                "transmission": m.transmission,
                "opacity": m.opacity,
                "emissive": m.emissive,
                "emissive_intensity": m.emissive_intensity,
                "emissive_light_only": m.emissive_light_only,
                "cast_shadow": m.cast_shadow,
                "triplanar_uv": m.triplanar_uv,
                "edge_bevel_mm": m.edge_bevel_mm,
                "double_sided": m.double_sided,
                "has_base_texture": m.base_tex.is_some(),
                "base_has_alpha": m.base_has_alpha,
                "normal_auto": m.normal_auto,
                "template": m.template,
                "tex_ref": tex_ref,
            })
        })
        .collect();

    let lights: Vec<Value> = p
        .ui_state
        .added_lights
        .iter()
        .map(|l| {
            let safe_name = ai.sanitizer.register_light(&l.state.name);
            json!({
                "name": safe_name,
                "kind": format!("{:?}", l.state.kind),
                "position": l.state.position,
                "direction": l.state.direction,
                "kelvin": l.state.temperature_kelvin,
                "color": l.state.color,
                "lumens": l.state.intensity,
                "range": l.state.range,
                "size": l.state.size,
                "on": l.state.on,
                "cast_shadow": l.state.cast_shadow,
                "ies_profile": l.state.ies_profile,
                "live_synced": l.state.live_sync_key.is_some(),
            })
        })
        .collect();

    json!({
        "bounds_min_m": p.info.bounds_min,
        "bounds_max_m": p.info.bounds_max,
        "triangles": p.info.triangles,
        "total_materials": p.model_mats.0.len(),
        "camera": current_camera_json(&p.orbit, &p.ui_state),
        "camera_locked": ai.lock_camera,
        "viewport_probe": viewport_probe,
        "environment": {
            "sun_azimuth_deg": p.sun.azimuth_deg,
            "sun_elevation_deg": p.sun.elevation_deg,
            "sun_intensity_lux": p.sun.intensity,
            "sun_kelvin": p.sun.temperature_kelvin,
            "north_offset_deg": p.ui_state.north_offset_deg,
            "sky_mode": format!("{:?}", p.ui_state.sky_mode),
            "env_intensity": p.ui_state.env_intensity,
            "cloud_on": p.ui_state.cloud_on,
            "cloud_kind": p.ui_state.cumulus_kind,
            "fog_on": p.ui_state.fog,
            "fog_density": p.ui_state.fog_density,
            "ground": p.ui_state.ground_kind.label(),
            "exposure_ev": p.ui_state.exposure_ev,
            "auto_exposure": p.ui_state.auto_exposure,
            "shadow_brightness": p.ui_state.shadow_brightness,
            "bounce_gi": p.ui_state.bounce_gi,
            "section_cut_enabled": p.ui_state.section_cut_enabled,
            "section_axis": match p.ui_state.section_axis { 0 => "X", 1 => "Y", _ => "Z" },
            "section_offset": p.ui_state.section_offset,
        },
        "render": {
            "engine": p.pt_job.engine.label(),
            "quality": p.ui_state.render_quality.name(),
            "resolution": crate::arunika_ui::render_resolution_name(p.ui_state.render_resolution),
            "denoise": p.ui_state.denoise,
            "saved_views_count": p.ui_state.custom_scenes.len() + p.info.scenes.len(),
        },
        "materials": mats,
        "lights": lights,
    })
}

fn decode_entry_swatch_rgba(entry: &MatEntry, images: &Assets<Image>) -> (image::RgbaImage, arunika_ai::telemetry::TextureAnalysis) {
    if let Some(handle) = entry.base_tex.as_ref() {
        if let Some(img) = images.get(handle) {
            if let Ok(dyn_img) = img.clone().try_into_dynamic() {
                let rgba = dyn_img.to_rgba8();
                let stats = analyze_texture_rgba(rgba.as_raw(), rgba.width(), rgba.height());
                let thumb = image::imageops::resize(&rgba, 96, 96, image::imageops::FilterType::Triangle);
                return (thumb, stats);
            }
        }
    }
    let r = (entry.albedo[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (entry.albedo[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (entry.albedo[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let a = (entry.opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let flat = image::RgbaImage::from_pixel(96, 96, image::Rgba([r, g, b, a]));
    let stats = analyze_texture_rgba(flat.as_raw(), 96, 96);
    (flat, stats)
}

fn infer_mesh_role_hint(entry: &MatEntry) -> &'static str {
    let lower = entry.name.to_ascii_lowercase();
    if entry.transmission > 0.2 || entry.opacity < 0.85 || lower.contains("glass") || lower.contains("kaca") {
        "thin_pane_or_glass"
    } else if lower.contains("roof") || lower.contains("atap") || lower.contains("ceiling") {
        "roof_or_ceiling"
    } else if lower.contains("floor") || lower.contains("lantai") || lower.contains("paving") || lower.contains("tile") {
        "horizontal_floor"
    } else if lower.contains("leaf") || lower.contains("foliage") || lower.contains("daun") || entry.base_has_alpha {
        "foliage_or_cutout"
    } else {
        "architectural_surface"
    }
}

fn build_swatches_result(
    ai: &mut AiDirectorState,
    p: &AiDirectorParams,
    max_materials: Option<usize>,
) -> (Value, Vec<ImageAttachment>) {
    let limit = max_materials.unwrap_or(24).clamp(1, 36);
    let mut tiles = Vec::new();
    let mut metadata = Vec::new();
    let ranked = ranked_material_indices(&p.model_mats.0, &p.meshes);

    for &(idx, tris) in ranked.iter().take(limit) {
        let entry = &p.model_mats.0[idx];
        let alias = ai.sanitizer.register_material(&entry.name);
        let (thumb, stats) = decode_entry_swatch_rgba(entry, &p.images);
        let role = infer_mesh_role_hint(entry);
        let category = infer_surface_hint(entry);
        tiles.push(SwatchTile {
            label: alias.clone(),
            rgba: thumb,
        });
        metadata.push(json!({
            "name": alias,
            "tris": tris,
            "category": category,
            "role_hint": role,
            "current_roughness": entry.roughness,
            "current_metallic": entry.metallic,
            "current_transmission": entry.transmission,
            "texture_stats": stats,
        }));
    }

    let cols = if tiles.len() <= 4 { 2 } else if tiles.len() <= 12 { 4 } else { 6 };
    let sheet = build_material_swatch_contact_sheet(&tiles, 96, cols);
    let mut images = Vec::new();
    if let Ok(b64) = encode_image_jpeg_base64(&sheet, 1024, 86) {
        images.push(ImageAttachment {
            label: "Material swatch contact sheet".to_string(),
            mime_type: "image/jpeg".to_string(),
            base64_data: b64,
        });
    }

    (
        json!({
            "swatch_count": metadata.len(),
            "total_materials": p.model_mats.0.len(),
            "swatches": metadata,
        }),
        images,
    )
}

fn apply_material_patches(
    ai: &AiDirectorState,
    p: &mut AiDirectorParams,
    updates: &[MaterialPatch],
) -> Value {
    let mut updated = Vec::new();
    let mut not_found = Vec::new();
    let mut skipped_signage_automaps = Vec::new();

    for patch in updates {
        let resolved_name = ai.sanitizer.resolve_material_name(&patch.material_name);
        let idx = p
            .model_mats
            .0
            .iter()
            .position(|m| m.name == resolved_name)
            .or_else(|| {
                p.model_mats
                    .0
                    .iter()
                    .position(|m| m.name.eq_ignore_ascii_case(&resolved_name))
            })
            .or_else(|| {
                let needle = resolved_name.trim().to_ascii_lowercase();
                if needle.is_empty() {
                    return None;
                }
                let mut matches = p
                    .model_mats
                    .0
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.name.to_ascii_lowercase().contains(&needle));
                let first = matches.next()?;
                if matches.next().is_none() {
                    Some(first.0)
                } else {
                    None
                }
            });
        let Some(idx) = idx else {
            not_found.push(patch.material_name.clone());
            continue;
        };

        let is_signage = {
            let entry = &p.model_mats.0[idx];
            let (_thumb, stats) = decode_entry_swatch_rgba(entry, &p.images);
            stats.likely_signage_or_graphic
        };

        // Try loading from local material library first if requested.
        if let Some(lib_name) = patch.library_material.as_deref() {
            let dir = library::library_dir(&p.ui_state);
            let entries = library::list_materials(&dir);
            if let Some(found) = entries
                .into_iter()
                .find(|le| le.name.eq_ignore_ascii_case(lib_name.trim()))
            {
                if let Ok(ov) = library::load_material(&found.path) {
                    let e = &mut p.model_mats.0[idx];
                    e.albedo = ov.albedo;
                    e.roughness = ov.roughness.clamp(0.0, 1.0);
                    e.metallic = ov.metallic.clamp(0.0, 1.0);
                    e.opacity = ov.opacity.clamp(0.0, 1.0);
                    e.transmission = ov.transmission.clamp(0.0, 1.0);
                    e.subsurface = ov.subsurface.clamp(0.0, 1.0);
                    e.clearcoat = ov.clearcoat.clamp(0.0, 1.0);
                    e.ior = ov.ior.clamp(1.0, 2.6);
                    e.specular = ov.specular.clamp(0.0, 1.0);
                }
            }
        }

        let entry = &mut p.model_mats.0[idx];
        if let Some(preset) = patch.template_preset.as_deref() {
            let key = preset.trim();
            if key.starts_with("Arch:") {
                apply_arch_preset_scalars(entry, key);
                if let Some(canon) = canonical_template_name(key) {
                    apply_pack_to_entry(
                        &mut p.tpl_cache,
                        canon,
                        entry,
                        &mut p.images,
                        &mut p.std_mats,
                    );
                }
            } else {
                entry.template = key.to_string();
                apply_template(entry, key);
                if let Some(canon) = canonical_template_name(key) {
                    apply_pack_to_entry(
                        &mut p.tpl_cache,
                        canon,
                        entry,
                        &mut p.images,
                        &mut p.std_mats,
                    );
                }
            }
        }

        if let Some(a) = patch.albedo {
            entry.albedo = [a[0].clamp(0.0, 1.0), a[1].clamp(0.0, 1.0), a[2].clamp(0.0, 1.0)];
        }
        if let Some(r) = patch.roughness {
            entry.roughness = r.clamp(0.0, 1.0);
            entry.metal_rough_dirty = true;
        }
        if let Some(m) = patch.metallic {
            entry.metallic = m.clamp(0.0, 1.0);
            entry.metal_rough_dirty = true;
        }
        if let Some(v) = patch.ior {
            entry.ior = v.clamp(1.0, 2.6);
        }
        if let Some(v) = patch.transmission {
            entry.transmission = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.subsurface {
            entry.subsurface = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.clearcoat {
            entry.clearcoat = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.opacity {
            entry.opacity = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.alpha_mask {
            entry.alpha_mask = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.specular {
            entry.specular = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.normal_strength {
            entry.normal = v.clamp(0.0, 2.0);
            entry.normal_on = entry.normal > 0.001;
        }
        if let Some(v) = patch.ao_strength {
            entry.ao = v.clamp(0.0, 2.0);
            entry.ao_on = entry.ao > 0.001;
        }
        if let Some(auto_on) = patch.auto_maps {
            if auto_on && is_signage {
                skipped_signage_automaps.push(patch.material_name.clone());
                entry.normal_auto = false;
                entry.parallax_scale = 0.0;
            } else if auto_on {
                p.ui_state.auto_maps_queue.push_back(idx);
            } else {
                entry.normal_auto = false;
                entry.rough_auto = false;
                entry.ao_auto = false;
                entry.depth_auto = false;
                entry.parallax_scale = 0.0;
            }
        }
        if let Some(v) = patch.emissive {
            entry.emissive = v;
        }
        if let Some(v) = patch.emissive_intensity {
            entry.emissive_intensity = v.max(0.0);
        }
        if let Some(c) = patch.emissive_color {
            entry.emissive_color = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
        }
        if let Some(v) = patch.emissive_light_only {
            entry.emissive_light_only = v;
        }
        if let Some(v) = patch.emissive_cast_shadow {
            entry.emissive_cast_shadow = v;
        }
        if let Some(v) = patch.cast_shadow {
            entry.cast_shadow = v;
        }
        if let Some(v) = patch.edge_bevel_mm {
            entry.edge_bevel_mm = v.clamp(0.0, 25.0);
        }
        if let Some(v) = patch.double_sided {
            entry.double_sided = v;
        }
        if let Some(v) = patch.thickness {
            entry.thickness = v.clamp(0.0, 2.0);
        }
        if let Some(c) = patch.attenuation_color {
            entry.attenuation_color = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
        }
        if let Some(v) = patch.attenuation_distance {
            entry.attenuation_distance = v.clamp(0.01, 200.0);
        }
        if let Some(v) = patch.anisotropy_strength {
            entry.anisotropy_strength = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.anisotropy_rotation_deg {
            entry.anisotropy_rotation_deg = v.rem_euclid(360.0);
        }
        if let Some(c) = patch.specular_tint {
            entry.specular_tint = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
        }
        if let Some(v) = patch.unlit {
            entry.unlit = v;
        }
        if let Some(v) = patch.parallax_scale {
            entry.parallax_scale = v.clamp(0.0, 0.25);
        }
        if let Some(v) = patch.emissive_range {
            entry.emissive_range = v.clamp(0.0, 100.0);
        }
        if let Some(v) = patch.emissive_fixture_visible {
            entry.emissive_fixture_visible = v;
        }
        if patch.clear_maps == Some(true) {
            entry.normal_map_path = None;
            entry.normal_tex = None;
            entry.normal_src_tex = None;
            entry.normal_auto = false;
            entry.normal = 1.0;
            entry.normal_on = true;
            entry.rough_map_path = None;
            entry.rough_src_tex = None;
            entry.rough_auto = false;
            entry.rough_on = true;
            entry.metal_map_path = None;
            entry.metal_src_tex = None;
            entry.metal_on = true;
            entry.ao_map_path = None;
            entry.occlusion_tex = None;
            entry.occlusion_src_tex = None;
            entry.ao_auto = false;
            entry.ao = 1.0;
            entry.ao_on = true;
            entry.depth_map_path = None;
            entry.depth_tex = None;
            entry.depth_auto = false;
            entry.depth_on = true;
            entry.parallax_scale = 0.0;
            entry.metal_rough_tex = None;
            entry.metal_rough_dirty = true;
        }
        if let Some(v) = patch.normal_on {
            entry.normal_on = v;
        }
        if let Some(v) = patch.rough_on {
            entry.rough_on = v;
            entry.metal_rough_dirty = true;
        }
        if let Some(v) = patch.metal_on {
            entry.metal_on = v;
            entry.metal_rough_dirty = true;
        }
        if let Some(v) = patch.ao_on {
            entry.ao_on = v;
        }
        if let Some(v) = patch.depth_on {
            entry.depth_on = v;
        }
        if let Some(v) = patch.metal_strength {
            entry.metal_strength = v.clamp(0.0, 1.0);
            entry.metal_rough_dirty = true;
        }
        if let Some(v) = patch.rough_strength {
            entry.rough_strength = v.clamp(0.0, 1.0);
            entry.metal_rough_dirty = true;
        }
        let mut uvs_changed = false;
        if patch.reset_uv == Some(true) {
            entry.tex_scale = 1.0;
            entry.tex_rot_deg = 0.0;
            entry.uv_stretch = [1.0, 1.0];
            entry.uv_offset = [0.0, 0.0];
            entry.uv_rotate_deg = 0.0;
            entry.uv_flip_h = false;
            entry.uv_flip_v = false;
            entry.triplanar_uv = false;
            uvs_changed = true;
        }
        if let Some(v) = patch.triplanar_uv {
            if entry.triplanar_uv != v {
                entry.triplanar_uv = v;
                uvs_changed = true;
            }
        }
        if let Some(s) = patch.uv_scale {
            let s = s.clamp(0.05, 20.0);
            entry.tex_scale = s;
            entry.uv_stretch = [s, s];
            uvs_changed = true;
        }
        if let Some(st) = patch.uv_stretch {
            entry.uv_stretch = [st[0].clamp(0.05, 20.0), st[1].clamp(0.05, 20.0)];
            uvs_changed = true;
        }
        if let Some(off) = patch.uv_offset {
            entry.uv_offset = [off[0].clamp(-10.0, 10.0), off[1].clamp(-10.0, 10.0)];
            uvs_changed = true;
        }
        if let Some(deg) = patch.uv_rotate_deg {
            entry.tex_rot_deg = deg;
            entry.uv_rotate_deg = deg;
            uvs_changed = true;
        }
        if let Some(v) = patch.uv_flip_h {
            entry.uv_flip_h = v;
            uvs_changed = true;
        }
        if let Some(v) = patch.uv_flip_v {
            entry.uv_flip_v = v;
            uvs_changed = true;
        }
        if let Some(spd) = patch.template_flow_speed {
            p.ui_state.template_flow_speed.insert(idx, spd.clamp(0.0, 5.0));
        }

        let mat_real_name = entry.name.clone();
        entry.user_edited = true;
        apply_material(entry, &mut p.std_mats);
        if uvs_changed {
            apply_uvs(entry, &mut p.meshes);
        }
        if let Some(layer_name) = patch.assign_to_layer.as_deref() {
            let ln = layer_name.trim();
            if !ln.is_empty() {
                p.ui_state.layer_material.insert(ln.to_string(), mat_real_name.clone());
            }
        }
        if let Some(layer_name) = patch.detach_from_layer.as_deref() {
            let ln = layer_name.trim();
            if !ln.is_empty() {
                p.ui_state.layer_material.remove(ln);
            }
        }
        updated.push(patch.material_name.clone());
    }

    json!({
        "updated": updated,
        "not_found": not_found,
        "skipped_signage_automaps": skipped_signage_automaps,
    })
}

fn parse_light_kind(s: Option<&str>) -> LightKind {
    match s.unwrap_or("Spot").trim().to_ascii_lowercase().as_str() {
        "point" => LightKind::Point,
        "rect" => LightKind::Rect,
        "strip" => LightKind::Strip,
        "disc" => LightKind::Disc,
        _ => LightKind::Spot,
    }
}

pub(crate) fn compute_light_direction(position: [f32; 3], aim_at: Option<[f32; 3]>, explicit: Option<[f32; 3]>) -> [f32; 3] {
    if let Some(target) = aim_at {
        let d = Vec3::from_array(target) - Vec3::from_array(position);
        if d.length_squared() > 1e-6 {
            return d.normalize().to_array();
        }
    }
    if let Some(dir) = explicit {
        let d = Vec3::from_array(dir);
        if d.length_squared() > 1e-6 {
            return d.normalize().to_array();
        }
    }
    [0.0, -1.0, 0.0]
}

pub(crate) fn normalize_ies_profile_name(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "downlight_wide" => "preset:wide_flood_80",
        "downlight" | "downlight_45" => "preset:downlight_45",
        "narrow_spot" => "preset:narrow_spot_25",
        "wide_flood" | "wide_flood_80" => "preset:wide_flood_80",
        "wall_washer" => "preset:wall_washer",
        "linear_grazer" => "preset:linear_grazer",
        "symmetric_pendant" => "preset:symmetric_pendant",
        _ => raw.trim(),
    }
}

fn apply_light_ops(
    commands: &mut Commands,
    ai: &mut AiDirectorState,
    p: &mut AiDirectorParams,
    ops: &[LightOp],
) -> Value {
    let mut added = Vec::new();
    let mut updated = Vec::new();
    let mut deleted = Vec::new();
    let mut clamped_notes = Vec::new();

    for op in ops {
        if let Some(link) = op.link_shared_defs {
            p.ui_state.light_link_shared_defs = link;
        }
        if let Some(show_src) = op.show_light_source {
            p.ui_state.show_light_source = show_src;
        }

        match op.action.to_ascii_lowercase().as_str() {
            "clear_non_synced" => {
                let mut i = 0;
                while i < p.ui_state.added_lights.len() {
                    if p.ui_state.added_lights[i].state.live_sync_key.is_none() {
                        deleted.push(p.ui_state.added_lights[i].state.name.clone());
                        lights::despawn_light(commands, &mut p.ui_state.added_lights, i);
                    } else {
                        i += 1;
                    }
                }
            }
            "delete" => {
                let target = ai.sanitizer.resolve_light_name(&op.name);
                if let Some(idx) = p
                    .ui_state
                    .added_lights
                    .iter()
                    .position(|l| l.state.name == target)
                {
                    lights::despawn_light(commands, &mut p.ui_state.added_lights, idx);
                    deleted.push(op.name.clone());
                }
            }
            "update" => {
                let mut indices = Vec::new();
                if let Some(tg) = op.target_group.as_deref() {
                    let tg_trim = tg.trim();
                    for (i, l) in p.ui_state.added_lights.iter().enumerate() {
                        if l.state
                            .group
                            .as_deref()
                            .is_some_and(|g| g.eq_ignore_ascii_case(tg_trim))
                        {
                            indices.push(i);
                        }
                    }
                } else {
                    let target = ai.sanitizer.resolve_light_name(&op.name);
                    if let Some(idx) = p
                        .ui_state
                        .added_lights
                        .iter()
                        .position(|l| l.state.name == target)
                    {
                        indices.push(idx);
                    }
                }

                // Resolve optional screen_uv anchor before mutating added_lights
                let uv_pos = op.screen_uv.and_then(|uv| {
                    let (hit_p, hit_n, mat) = resolve_screen_uv_hit(uv, p)?;
                    let default_off = if mat.is_none() { 0.25 } else { 0.15 };
                    let off = op.surface_offset_m.unwrap_or(default_off).clamp(-0.5, 5.0);
                    Some((hit_p + hit_n.normalize_or_zero() * off).to_array())
                });

                for idx in indices {
                    if let Some(new_kind_str) = op.kind.as_deref() {
                        let nk = parse_light_kind(Some(new_kind_str));
                        if p.ui_state.added_lights[idx].state.kind != nk {
                            lights::change_light_kind(
                                commands,
                                &mut p.meshes,
                                &mut p.std_mats,
                                &mut p.ui_state.added_lights,
                                idx,
                                nk,
                            );
                        }
                    }
                    let mut effective_op = op.clone();
                    if let Some(pos) = uv_pos {
                        effective_op.position = Some(pos);
                    } else if let Some(pos) = effective_op.position {
                        let (clamped, did_clamp) =
                            clamp_world_point_to_viewport(Vec3::from_array(pos), p);
                        if did_clamp {
                            clamped_notes.push(format!("{}: clamped_to_viewport", op.name));
                            effective_op.position = Some(clamped.to_array());
                        }
                    }
                    let st = &mut p.ui_state.added_lights[idx].state;
                    apply_light_op_fields(st, &effective_op);
                    updated.push(st.name.clone());
                }
            }
            _ => {
                let kind = parse_light_kind(op.kind.as_deref());
                let (pos, was_clamped) = if let Some(uv) = op.screen_uv {
                    if let Some((hit_p, hit_n, mat)) = resolve_screen_uv_hit(uv, p) {
                        let default_off = if mat.is_none() { 0.25 } else { 0.15 };
                        let off = op.surface_offset_m.unwrap_or(default_off).clamp(-0.5, 5.0);
                        ((hit_p + hit_n.normalize_or_zero() * off).to_array(), false)
                    } else {
                        let fallback = op.position.unwrap_or([
                            p.orbit.target.x,
                            (p.info.bounds_max[1] - 0.35).max(2.4),
                            p.orbit.target.z,
                        ]);
                        let (clamped, dc) = clamp_world_point_to_viewport(Vec3::from_array(fallback), p);
                        (clamped.to_array(), dc)
                    }
                } else if let Some(raw_pos) = op.position {
                    let (clamped, dc) = clamp_world_point_to_viewport(Vec3::from_array(raw_pos), p);
                    (clamped.to_array(), dc)
                } else {
                    let def_pos = [
                        p.orbit.target.x,
                        (p.info.bounds_max[1] - 0.35).max(2.4),
                        p.orbit.target.z,
                    ];
                    (def_pos, false)
                };

                let mut st = lights::default_state(kind, Vec3::from_array(pos));
                if !op.name.trim().is_empty() {
                    st.name = op.name.trim().to_string();
                } else {
                    st.name = format!("AI {} {}", kind.label(), p.ui_state.added_lights.len() + 1);
                }
                if was_clamped {
                    clamped_notes.push(format!("{}: clamped_to_viewport", st.name));
                }
                st.fixture_visible = op.fixture_visible.unwrap_or(false);
                st.light_only = op.light_only.unwrap_or(false);
                let mut effective_op = op.clone();
                effective_op.position = Some(pos);
                apply_light_op_fields(&mut st, &effective_op);
                let alias = ai.sanitizer.register_light(&st.name);
                lights::spawn_light(
                    commands,
                    &mut p.meshes,
                    &mut p.std_mats,
                    &mut p.ui_state.added_lights,
                    st,
                );
                added.push(alias);
            }
        }
    }

    let mut out = json!({
        "added": added,
        "updated": updated,
        "deleted": deleted,
        "total_lights": p.ui_state.added_lights.len(),
    });
    if !clamped_notes.is_empty() {
        out.as_object_mut()
            .unwrap()
            .insert("clamped_to_viewport".to_string(), json!(clamped_notes));
    }
    out
}

fn apply_light_op_fields(st: &mut LightState, op: &LightOp) {
    if let Some(pos) = op.position {
        st.position = pos;
    }
    if op.aim_at.is_some() || op.direction.is_some() {
        st.direction = compute_light_direction(st.position, op.aim_at, op.direction);
    }
    if let Some(ra) = op.right_axis {
        let v = Vec3::from_array(ra);
        if v.length_squared() > 1e-6 {
            st.right_axis = Some(v.normalize().to_array());
        }
    }
    if let Some(ref grp) = op.group {
        let trimmed = grp.trim();
        st.group = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }
    if let Some(k) = op.temperature_kelvin {
        let k = k.clamp(1800.0, 12000.0);
        st.temperature_kelvin = k;
        st.color = lights::kelvin_to_rgb(k);
    }
    if let Some(c) = op.color {
        st.color = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
    }
    if let Some(lm) = op.intensity_lumens {
        st.intensity = lm.clamp(0.0, 500_000.0);
    }
    if let Some(r) = op.range {
        st.range = r.clamp(0.5, 120.0);
    }
    if let Some(sz) = op.size {
        st.size = sz.clamp(0.02, 10.0);
    }
    if let Some(inner) = op.inner_angle_deg {
        st.inner_angle_deg = inner.clamp(1.0, 85.0);
    }
    if let Some(outer) = op.outer_angle_deg {
        st.outer_angle_deg = outer.clamp(5.0, 89.0);
    }
    let (ni, no) = lights::normalize_spot_angles(st.inner_angle_deg, st.outer_angle_deg);
    st.inner_angle_deg = ni;
    st.outer_angle_deg = no;
    if let Some(cs) = op.cast_shadow {
        st.cast_shadow = cs;
    }
    if let Some(fv) = op.fixture_visible {
        st.fixture_visible = fv;
    }
    if let Some(lo) = op.light_only {
        st.light_only = lo;
    }
    if let Some(on) = op.on {
        st.on = on;
    }
    if let Some(ies) = op.ies_profile.as_deref() {
        let t = ies.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("off") {
            st.ies_profile = None;
        } else {
            let norm = normalize_ies_profile_name(t);
            if crate::ies::resolve_ies_profile(norm).is_some() {
                st.ies_profile = Some(norm.to_string());
            }
        }
    }
}

fn apply_environment_patch(p: &mut AiDirectorParams, patch: &EnvironmentPatch) -> Value {
    if let Some(preset) = patch.time_of_day_preset.as_deref() {
        match preset.to_ascii_lowercase().as_str() {
            "noon" => apply_day_preset(&mut p.sun, &mut p.ui_state),
            "blazing" => {
                p.sun.intensity = 110_000.0;
                p.sun.temperature_kelvin = 5800.0;
                p.sun.elevation_deg = 62.0;
                p.ui_state.exposure_ev = 0.0;
                p.ui_state.env_intensity = 1.05;
                p.ui_state.cloud_on = false;
            }
            "overcast" => {
                p.sun.intensity = 15_000.0;
                p.sun.temperature_kelvin = 6800.0;
                p.ui_state.cloud_on = true;
                p.ui_state.cumulus_kind = "Stratus".to_string();
                p.ui_state.cloud_amount = 0.7;
            }
            "dusk" => {
                p.sun.elevation_deg = 4.0;
                p.sun.intensity = 2_500.0;
                p.sun.temperature_kelvin = 3000.0;
                p.ui_state.exposure_ev = 0.0;
                p.ui_state.env_intensity = 1.0;
            }
            "night" => apply_night_preset(&mut p.sun, &mut p.ui_state),
            _ => {}
        }
    }
    if let Some(v) = patch.sun_azimuth_deg {
        p.sun.azimuth_deg = v.rem_euclid(360.0);
    }
    if let Some(v) = patch.sun_elevation_deg {
        p.sun.elevation_deg = v.clamp(-30.0, 90.0);
    }
    if let Some(v) = patch.sun_intensity {
        p.sun.intensity = v.clamp(0.0, 200_000.0);
    }
    if let Some(v) = patch.sun_kelvin {
        p.sun.temperature_kelvin = v.clamp(1800.0, 12000.0);
    }
    if let Some(v) = patch.north_offset_deg {
        p.ui_state.north_offset_deg = v.rem_euclid(360.0);
    }
    if let Some(sm) = patch.sky_mode.as_deref() {
        p.ui_state.sky_mode = match sm.to_ascii_lowercase().as_str() {
            "custom" => SkyMode::Custom,
            "hdri" => SkyMode::Hdri,
            _ => SkyMode::GeoSky,
        };
    }
    if let Some(c) = patch.custom_sky_color {
        p.ui_state.custom_sky_color = [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)];
    }
    if let Some(v) = patch.env_intensity {
        p.ui_state.env_intensity = v.clamp(0.05, 4.0);
    }
    if let Some(v) = patch.cloud_on {
        p.ui_state.cloud_on = v;
    }
    if let Some(ck) = patch.cloud_kind.as_deref() {
        p.ui_state.cumulus_kind = ck.to_string();
    }
    if let Some(v) = patch.cloud_amount {
        p.ui_state.cloud_amount = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.mid_clouds {
        p.ui_state.mid_clouds = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.cirrus {
        p.ui_state.cirrus = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.random_seed {
        p.ui_state.random_seed = v as i32;
    }
    if patch.clear_hdri == Some(true) {
        p.ui_state.hdri_path = None;
    }
    if let Some(hp) = patch.hdri_path.as_deref() {
        let trimmed = hp.trim();
        if !trimmed.is_empty() {
            p.ui_state.hdri_path = Some(PathBuf::from(trimmed));
            if patch.sky_mode.is_none() {
                p.ui_state.sky_mode = SkyMode::Hdri;
            }
        }
    }
    if let Some(v) = patch.fog_on {
        p.ui_state.fog = v;
    }
    if let Some(v) = patch.fog_density {
        p.ui_state.fog_density = v.clamp(0.0, 0.05);
    }
    if let Some(gk) = patch.ground_kind.as_deref() {
        p.ui_state.ground_kind = GroundKind::from_label(gk);
    }
    if let Some(v) = patch.ground_brightness {
        p.ui_state.ground_brightness = v.clamp(0.5, 2.0);
    }
    if let Some(v) = patch.caustics {
        p.ui_state.caustics = v;
    }
    if let Some(v) = patch.exposure_ev {
        p.ui_state.exposure_ev = v.clamp(-5.0, 5.0);
    }
    if let Some(v) = patch.auto_exposure {
        p.ui_state.auto_exposure = v;
    }
    if let Some(v) = patch.auto_exposure_max_boost {
        p.ui_state.auto_exposure_max_boost = v.clamp(0.0, 5.0);
    }
    if let Some(v) = patch.shadow_brightness {
        p.ui_state.shadow_brightness = v.clamp(0.0, 5.0);
    }
    if let Some(sq) = patch.shadow_quality.as_deref() {
        p.ui_state.shadow_quality = project::shadow_quality_from_name(sq);
    }
    if let Some(v) = patch.soft_shadows {
        p.ui_state.soft_shadows = v;
    }
    if let Some(vp) = patch.view_preset.as_deref() {
        p.ui_state.view_preset = match vp.trim().to_ascii_lowercase().as_str() {
            "draft" => ViewPreset::Draft,
            "high" => ViewPreset::High,
            _ => ViewPreset::Balanced,
        };
    }
    if let Some(v) = patch.bounce_gi {
        p.ui_state.bounce_gi = v.clamp(0.0, 2.5);
    }
    if let Some(v) = patch.section_cut_enabled {
        p.ui_state.section_cut_enabled = v;
        p.ui_state.section_cut_dirty = true;
    }
    if let Some(axis) = patch.section_axis.as_deref() {
        p.ui_state.section_axis = match axis.trim().to_ascii_lowercase().as_str() {
            "x" | "0" => 0,
            "y" | "1" => 1,
            _ => 2,
        };
        p.ui_state.section_cut_dirty = true;
    }
    if let Some(v) = patch.section_offset {
        p.ui_state.section_offset = v.clamp(0.0, 1.0);
        p.ui_state.section_cut_dirty = true;
    }
    if let Some(v) = patch.section_flip {
        p.ui_state.section_flip = v;
        p.ui_state.section_cut_dirty = true;
    }
    if let Some(v) = patch.section_show_plane {
        p.ui_state.section_show_plane = v;
        p.ui_state.section_cut_dirty = true;
    }

    json!({
        "sun_azimuth_deg": p.sun.azimuth_deg,
        "sun_elevation_deg": p.sun.elevation_deg,
        "sun_intensity": p.sun.intensity,
        "sun_kelvin": p.sun.temperature_kelvin,
        "exposure_ev": p.ui_state.exposure_ev,
        "auto_exposure": p.ui_state.auto_exposure,
        "bounce_gi": p.ui_state.bounce_gi,
        "shadow_quality": p.ui_state.shadow_quality.name(),
        "soft_shadows": p.ui_state.soft_shadows,
        "view_preset": p.ui_state.view_preset.name(),
        "section_cut_enabled": p.ui_state.section_cut_enabled,
        "ground": p.ui_state.ground_kind.label(),
    })
}

/// Pure geometric architectural framing computation (100% deterministic & testable).
pub(crate) fn compute_architectural_facade_frame(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    facade: &str,
    eye_height_m: f32,
    fov_h_deg: f32,
) -> (Vec3, Vec3, f32) {
    let bmin = Vec3::from_array(bounds_min);
    let bmax = Vec3::from_array(bounds_max);
    let center = (bmin + bmax) * 0.5;
    let extent = (bmax - bmin).max(Vec3::splat(1.0));
    let max_xz = extent.x.max(extent.z);
    let half_fov = (fov_h_deg.clamp(15.0, 120.0).to_radians()) * 0.5;
    let dist = ((max_xz * 0.85) / half_fov.tan().max(0.25))
        .max(extent.y * 1.1)
        .clamp(4.0, 160.0);

    let yaw_deg: f32 = match facade.to_ascii_lowercase().as_str() {
        "front" => 0.0,
        "right" => 90.0,
        "back" => 180.0,
        "left" => 270.0,
        "threequarterleft" => 320.0,
        "threequarterright" => 40.0,
        _ => 35.0, // Hero architectural 3/4 view
    };
    let yaw = yaw_deg.to_radians();
    let dir_xz = Vec3::new(yaw.sin(), 0.0, yaw.cos());
    let eye_y = bmin.y + eye_height_m.clamp(0.5, 30.0);
    let target_y = (bmin.y + extent.y * 0.42).max(eye_y);
    let target = Vec3::new(center.x, target_y, center.z);
    let eye = Vec3::new(center.x + dir_xz.x * dist, eye_y, center.z + dir_xz.z * dist);

    // Gentle upward vertical lens shift in 2-Pt mode keeps roofline comfortably framed.
    let roof_clearance_m = (bmax.y - eye_y).max(0.0);
    let vertical_shift = ((roof_clearance_m / dist) * 0.35).clamp(0.02, 0.24);
    (eye, target, vertical_shift)
}

fn apply_camera_patch(ai: &AiDirectorState, p: &mut AiDirectorParams, patch: &CameraPatch) -> Value {
    if !ai.lock_camera {
        if let Some(focal) = patch.focal_mm {
            let f = focal.clamp(14.0, 200.0);
            p.ui_state.focal_mm = f;
            p.ui_state.fov_h_deg = 2.0 * (18.0 / f).atan().to_degrees();
        } else if let Some(fov) = patch.fov_h_deg {
            let f = fov.clamp(15.0, 120.0);
            p.ui_state.fov_h_deg = f;
            p.ui_state.focal_mm = 18.0 / (f.to_radians() / 2.0).tan();
        }

        if let Some(dm) = patch.display_mode.as_deref() {
            p.ui_state.display_mode = project::display_mode_from_name(dm);
        }

        if let Some(facade) = patch.frame_facade.as_deref() {
            let eye_h = patch.eye_height_m.unwrap_or(1.65);
            let (eye, target, auto_shift) = compute_architectural_facade_frame(
                p.info.bounds_min,
                p.info.bounds_max,
                facade,
                eye_h,
                p.ui_state.fov_h_deg,
            );
            let offset = eye - target;
            let dist = offset.length().max(0.25);
            p.orbit.target = target;
            p.orbit.distance = dist;
            p.orbit.pitch = (offset.y / dist).clamp(-0.99, 0.99).asin();
            p.orbit.yaw = offset.x.atan2(offset.z);
            if patch.display_mode.is_none() {
                p.ui_state.display_mode = DisplayMode::TwoPoint;
            }
            p.ui_state.vertical_shift = patch.vertical_shift.unwrap_or(auto_shift).clamp(-0.5, 0.5);
        } else if patch.eye.is_some() || patch.target.is_some() {
            let old_eye = p.orbit.position();
            let target = patch.target.map(Vec3::from_array).unwrap_or(p.orbit.target);
            let eye = patch.eye.map(Vec3::from_array).unwrap_or(old_eye);
            let offset = eye - target;
            let dist = offset.length().max(0.25);
            p.orbit.target = target;
            p.orbit.distance = dist;
            p.orbit.pitch = (offset.y / dist).clamp(-0.99, 0.99).asin();
            p.orbit.yaw = offset.x.atan2(offset.z);
        }

        if let Some(vs) = patch.vertical_shift {
            p.ui_state.vertical_shift = vs.clamp(-0.5, 0.5);
        }
    }

    if let Some(v) = patch.dof_enabled {
        p.ui_state.dof_enabled = v;
    }
    if let Some(bokeh) = patch.dof_bokeh {
        p.ui_state.dof_bokeh = bokeh;
    }
    if let Some(v) = patch.dof_focal_distance {
        p.ui_state.dof_focal_distance = v.max(0.2);
    }
    if let Some(v) = patch.dof_aperture_f_stops {
        p.ui_state.dof_aperture_f_stops = v.clamp(1.0, 16.0);
    }

    let mut out = current_camera_json(&p.orbit, &p.ui_state);
    if ai.lock_camera {
        let obj = out.as_object_mut().unwrap();
        obj.insert("camera_locked".to_string(), json!(true));
        obj.insert(
            "note".to_string(),
            json!("Camera framing is locked to the user's viewport; only DoF settings were applied."),
        );
    }
    out
}

fn apply_view_op(ai: &AiDirectorState, p: &mut AiDirectorParams, op: &ViewOp) -> Value {
    let view_name = if op.name.trim().is_empty() {
        format!("AI View {}", p.ui_state.custom_scenes.len() + 1)
    } else {
        op.name.trim().to_string()
    };
    match op.action.to_ascii_lowercase().as_str() {
        "select_view" => {
            if ai.lock_camera {
                return json!({
                    "camera_locked": true,
                    "note": "View switching skipped because camera lock is active."
                });
            }
            if let Some(idx) = p
                .ui_state
                .custom_scenes
                .iter()
                .position(|c| c.name.eq_ignore_ascii_case(&view_name))
            {
                p.ui_state.custom_scene_request = Some(idx);
                return json!({"selected_custom_view": view_name});
            }
            if let Some(idx) = p
                .info
                .scenes
                .iter()
                .position(|s| s.name.eq_ignore_ascii_case(&view_name))
            {
                p.ui_state.scene_request = Some(idx);
                return json!({"selected_file_view": view_name});
            }
            json!({"error": format!("View '{}' not found", view_name)})
        }
        "add_to_queue" => {
            let entry = queue_entry_from_view(
                view_name.clone(),
                RenderMode::Image,
                &p.orbit,
                p.ui_state.fov_h_deg,
                p.ui_state.display_mode,
                p.ui_state.render_quality,
                Some(SceneLook::capture(&p.ui_state, &p.sun)),
                format!("{}.png", view_name.replace(' ', "_")),
            );
            p.ui_state.queue_entries.push(entry);
            json!({
                "queued_view": view_name,
                "queue_len": p.ui_state.queue_entries.len(),
            })
        }
        _ => {
            p.ui_state.custom_scene_counter += 1;
            let scene = CustomScene {
                name: view_name.clone(),
                target: p.orbit.target.to_array(),
                yaw: p.orbit.yaw,
                pitch: p.orbit.pitch,
                distance: p.orbit.distance,
                fov_h_deg: p.ui_state.fov_h_deg,
                display_mode: project::display_mode_name(p.ui_state.display_mode).to_string(),
                hidden_layers: p.ui_state.hidden_layers.clone(),
                look: Some(SceneLook::capture(&p.ui_state, &p.sun)),
            };
            p.ui_state.custom_scenes.push(scene);
            json!({
                "saved_view": view_name,
                "saved_views_count": p.ui_state.custom_scenes.len(),
            })
        }
    }
}

fn apply_post_fx_patch(p: &mut AiDirectorParams, patch: &PostFxPatch) -> Value {
    if let Some(tm) = patch.tonemapping.as_deref() {
        p.ui_state.tonemapping = match tm.to_ascii_lowercase().as_str() {
            "aces fitted" | "aces" => Tonemapping::AcesFitted,
            "reinhard" => Tonemapping::Reinhard,
            "none" => Tonemapping::None,
            _ => Tonemapping::AgX,
        };
    }
    if let Some(v) = patch.bloom_intensity {
        p.ui_state.bloom_intensity = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.grade_enabled {
        p.ui_state.grade_enabled = v;
    }
    if let Some(v) = patch.grade_saturation {
        p.ui_state.grade_saturation = v.clamp(0.0, 2.0);
    }
    if let Some(v) = patch.grade_contrast {
        p.ui_state.grade_contrast = v.clamp(0.5, 2.0);
    }
    if let Some(v) = patch.sharpen_enabled {
        p.ui_state.sharpen_enabled = v;
    }
    if let Some(v) = patch.sharpen_amount {
        p.ui_state.sharpen_amount = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.vignette_enabled {
        p.ui_state.vignette_enabled = v;
    }
    if let Some(v) = patch.vignette_intensity {
        p.ui_state.vignette_intensity = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.vignette_radius {
        p.ui_state.vignette_radius = v.clamp(0.1, 2.0);
    }
    if let Some(v) = patch.grain_enabled {
        p.ui_state.grain_enabled = v;
    }
    if let Some(v) = patch.grain_amount {
        p.ui_state.grain_amount = v.clamp(0.0, 1.0);
    }
    if let Some(v) = patch.ca_enabled {
        p.ui_state.ca_enabled = v;
    }
    if let Some(v) = patch.ca_intensity {
        p.ui_state.ca_intensity = v.clamp(0.0, 0.1);
    }
    if let Some(v) = patch.distortion_enabled {
        p.ui_state.distortion_enabled = v;
    }
    if let Some(v) = patch.distortion_intensity {
        p.ui_state.distortion_intensity = v.clamp(-1.0, 1.0);
    }
    if let Some(v) = patch.ssao_enabled {
        p.ui_state.ssao_enabled = v;
    }
    if let Some(v) = patch.ssao_radius {
        p.ui_state.ssao_radius = v.clamp(0.1, 2.0);
    }
    if let Some(q) = patch.ssao_quality {
        p.ui_state.ssao_quality = q.min(3);
    }
    if let Some(v) = patch.dof_enabled {
        p.ui_state.dof_enabled = v;
    }
    if let Some(bokeh) = patch.dof_bokeh {
        p.ui_state.dof_bokeh = bokeh;
    }
    if let Some(v) = patch.dof_focal_distance {
        p.ui_state.dof_focal_distance = v.max(0.2);
    }
    if let Some(v) = patch.dof_aperture_f_stops {
        p.ui_state.dof_aperture_f_stops = v.clamp(1.0, 16.0);
    }

    json!({
        "tonemapping": project::tonemapping_name(p.ui_state.tonemapping),
        "bloom_intensity": p.ui_state.bloom_intensity,
        "grade_enabled": p.ui_state.grade_enabled,
        "distortion_enabled": p.ui_state.distortion_enabled,
        "ssao_enabled": p.ui_state.ssao_enabled,
        "dof_enabled": p.ui_state.dof_enabled,
    })
}

fn trigger_single_render_now(ui: &mut UiState, model_path: &std::path::Path) {
    let out = screenshot_path(model_path, &ui.render_output_dir, ui.render_exr);
    ui.clean_shot_requested = Some(crate::CleanShotRequest {
        out,
        queue_entry: None,
        preview: false,
        quality: ui.render_quality,
    });
}

fn apply_render_patch(
    ai: &mut AiDirectorState,
    p: &mut AiDirectorParams,
    patch: &RenderPatch,
) -> Value {
    if let Some(eng) = patch.engine.as_deref() {
        p.pt_job.engine = match eng.to_ascii_lowercase().as_str() {
            "studiopathtrace" | "studio" => RenderEngineKind::StudioPathTrace,
            _ => RenderEngineKind::RealtimeTiled,
        };
    } else if let Some(live_pt) = patch.live_pt_enabled {
        p.pt_job.engine = if live_pt {
            RenderEngineKind::StudioPathTrace
        } else {
            RenderEngineKind::RealtimeTiled
        };
    }
    if let Some(res) = patch.resolution.as_deref() {
        p.ui_state.render_resolution = match res.to_ascii_lowercase().as_str() {
            "720p" => RenderResolution::P720,
            "1080p" => RenderResolution::P1080,
            "2k" => RenderResolution::P2K,
            "4k" => RenderResolution::P4K,
            _ => RenderResolution::FollowWindow,
        };
    }
    if let Some(q) = patch.quality.as_deref() {
        p.ui_state.render_quality = match q.to_ascii_lowercase().as_str() {
            "high" => RenderQuality::High,
            "ultra" => RenderQuality::Ultra,
            _ => RenderQuality::Medium,
        };
    }
    if let Some(spp) = patch.studio_spp {
        p.pt_job.spp_override = Some(spp.clamp(8, 512));
    }
    if let Some(bounces) = patch.max_bounces {
        p.pt_job.max_bounces = bounces.clamp(2, 12);
    }
    if let Some(mode) = patch.render_mode.as_deref() {
        p.ui_state.render_mode = match mode.trim().to_ascii_lowercase().as_str() {
            "panorama" => RenderMode::Panorama,
            "video" => RenderMode::Video,
            _ => RenderMode::Image,
        };
    }
    if let Some(ar) = patch.aspect_ratio.as_deref() {
        p.ui_state.aspect = aspect_ratio_from_name(ar.trim());
    }
    if let Some(v) = patch.denoise {
        p.ui_state.denoise = v;
        p.ui_state.denoise_explicit = true;
    }
    if let Some(v) = patch.export_exr {
        p.ui_state.render_exr = v;
    }
    if let Some(v) = patch.export_mat_id {
        p.ui_state.export_mat_id = v;
    }
    if let Some(v) = patch.export_depth {
        p.ui_state.export_depth = v;
    }
    if let Some(v) = patch.transparent_bg {
        p.ui_state.transparent_bg = v;
    }
    if let Some(v) = patch.watermark_enabled {
        p.ui_state.watermark_enabled = v;
    }
    if let Some(txt) = patch.watermark_text.as_deref() {
        p.ui_state.watermark_text = txt.to_string();
    }
    if let Some(op) = patch.watermark_opacity {
        p.ui_state.watermark_opacity = op.clamp(0.05, 1.0);
    }

    let action = patch.action.as_deref().unwrap_or("configure_only");
    let status = match action.to_ascii_lowercase().as_str() {
        "queue_current_view" => {
            let entry = queue_entry_from_view(
                format!("AI Render {}", p.ui_state.queue_entries.len() + 1),
                p.ui_state.render_mode,
                &p.orbit,
                p.ui_state.fov_h_deg,
                p.ui_state.display_mode,
                p.ui_state.render_quality,
                Some(SceneLook::capture(&p.ui_state, &p.sun)),
                format!("ai_render_{}.png", p.ui_state.queue_entries.len() + 1),
            );
            p.ui_state.queue_entries.push(entry);
            "queued_current_view"
        }
        "start_queue" => {
            if p.ui_state.queue_entries.is_empty() {
                "queue_empty"
            } else if ai.config.autopilot_render {
                crate::arunika_ui::start_confirmed_queue(&mut p.ui_state);
                "started_queue_autopilot"
            } else {
                p.ui_state.queue_confirm_open = true;
                "opened_queue_confirmation"
            }
        }
        "render_now" => {
            if ai.config.autopilot_render {
                trigger_single_render_now(&mut p.ui_state, &p.model_path.0);
                "started_render_autopilot"
            } else {
                ai.pending_render_approval = Some(PendingRenderApproval {
                    engine: p.pt_job.engine,
                    resolution: p.ui_state.render_resolution,
                    quality: p.ui_state.render_quality,
                    studio_spp: p
                        .pt_job
                        .spp_override
                        .unwrap_or_else(|| p.pt_job.effective_spp(p.ui_state.render_quality)),
                });
                "awaiting_user_approval_in_ai_panel"
            }
        }
        _ => "configured",
    };

    json!({
        "status": status,
        "engine": p.pt_job.engine.label(),
        "resolution": crate::arunika_ui::render_resolution_name(p.ui_state.render_resolution),
        "quality": p.ui_state.render_quality.name(),
        "max_bounces": p.pt_job.max_bounces,
        "denoise": p.ui_state.denoise,
        "watermark_enabled": p.ui_state.watermark_enabled,
    })
}

fn apply_scene_op_inner(
    lock_camera: bool,
    ui: &mut UiState,
    orbit: &OrbitState,
    op: &SceneOp,
) -> Value {
    if let Some(layers) = op.hide_layers.as_deref() {
        for l in layers {
            let t = l.trim();
            if !t.is_empty() && !ui.hidden_layers.iter().any(|x| x == t) {
                ui.hidden_layers.push(t.to_string());
            }
        }
    }
    if let Some(layers) = op.show_layers.as_deref() {
        for l in layers {
            let t = l.trim();
            ui.hidden_layers.retain(|x| x != t);
        }
    }
    if let Some(objs) = op.hide_objects.as_deref() {
        for o in objs {
            let t = o.trim();
            if !t.is_empty() {
                ui.hidden_objects.insert(t.to_string());
            }
        }
    }
    if let Some(objs) = op.show_objects.as_deref() {
        for o in objs {
            ui.hidden_objects.remove(o.trim());
        }
    }
    if let Some(objs) = op.lock_objects.as_deref() {
        for o in objs {
            let t = o.trim();
            if !t.is_empty() {
                ui.locked_objects.insert(t.to_string());
            }
        }
    }
    if let Some(objs) = op.unlock_objects.as_deref() {
        for o in objs {
            ui.locked_objects.remove(o.trim());
        }
    }

    let mut dm_note: Option<&'static str> = None;
    if let Some(dm) = op.display_mode.as_deref() {
        if lock_camera {
            dm_note = Some("display_mode kept locked to current camera framing");
        } else {
            ui.display_mode = project::display_mode_from_name(dm);
        }
    }
    if let Some(cg) = op.composition_grid.as_deref() {
        ui.comp_grid = match cg.trim().to_ascii_lowercase().as_str() {
            "ruleofthirds" | "3rds" | "thirds" => CompositionGrid::RuleOfThirds,
            "goldenratio" | "phi" | "golden" => CompositionGrid::GoldenRatio,
            "diagonal" | "diag" => CompositionGrid::Diagonal,
            "crosshair" | "+" => CompositionGrid::Crosshair,
            _ => CompositionGrid::Off,
        };
    }
    if let Some(v) = op.show_light_source {
        ui.show_light_source = v;
    }
    if let Some(v) = op.render_frame_visible {
        ui.render_frame_visible = v;
    }
    if op.clear_tour == Some(true) {
        ui.tour_waypoints.clear();
        ui.tour_playing = false;
        ui.tour_index = 0;
        ui.tour_t = 0.0;
    }
    if let Some(wp_name) = op.add_tour_waypoint.as_deref() {
        let label = if wp_name.trim().is_empty() {
            format!("AI Waypoint {}", ui.tour_waypoints.len() + 1)
        } else {
            wp_name.trim().to_string()
        };
        ui.tour_waypoints.push(TourWaypoint {
            name: label,
            target: orbit.target.to_array(),
            yaw: orbit.yaw,
            pitch: orbit.pitch,
            distance: orbit.distance,
            fov_h_deg: ui.fov_h_deg,
        });
    }
    if let Some(tmpl) = op.camera_move_template.as_deref() {
        let lbl = tmpl.trim();
        if !lbl.is_empty() {
            add_camera_movement(ui, orbit, lbl);
        }
    }

    let mut out = json!({
        "hidden_layers": ui.hidden_layers.len(),
        "hidden_objects": ui.hidden_objects.len(),
        "locked_objects": ui.locked_objects.len(),
        "composition_grid": ui.comp_grid.label(),
        "show_light_source": ui.show_light_source,
        "render_frame_visible": ui.render_frame_visible,
        "tour_waypoints": ui.tour_waypoints.len(),
        "video_clips": ui.clips.len(),
    });
    if let Some(n) = dm_note {
        out.as_object_mut()
            .unwrap()
            .insert("note".to_string(), json!(n));
    }
    out
}

fn apply_scene_op(ai: &AiDirectorState, p: &mut AiDirectorParams, op: &SceneOp) -> Value {
    apply_scene_op_inner(ai.lock_camera, &mut p.ui_state, &p.orbit, op)
}

fn revert_checkpoint(
    commands: &mut Commands,
    cp: &AiCheckpoint,
    p: &mut AiDirectorParams,
) {
    let prev_undo = std::mem::take(&mut p.ui_state.undo_stack);
    let prev_redo = std::mem::take(&mut p.ui_state.redo_stack);
    let prev_layer_applied = p.ui_state.layer_material_applied.clone();

    project::apply(
        &cp.project,
        &mut p.sun,
        &mut p.ui_state,
        &mut p.orbit,
        &mut p.model_mats.0,
        &mut p.std_mats,
        &mut p.meshes,
        commands,
    );

    // Restore embedded/procedural Image handles that `project::apply` cannot reload when path == None.
    for entry in &mut p.model_mats.0 {
        if let Some(h) = cp.mat_handles.get(&entry.name) {
            entry.base_tex = h.base_tex.clone();
            entry.base_has_alpha = h.base_has_alpha;
            entry.normal_tex = h.normal_tex.clone();
            entry.normal_src_tex = h.normal_src_tex.clone();
            entry.occlusion_tex = h.occlusion_tex.clone();
            entry.occlusion_src_tex = h.occlusion_src_tex.clone();
            entry.metal_rough_tex = h.metal_rough_tex.clone();
            entry.metal_src_tex = h.metal_src_tex.clone();
            entry.rough_src_tex = h.rough_src_tex.clone();
            entry.depth_tex = h.depth_tex.clone();
            apply_material(entry, &mut p.std_mats);
        }
    }

    p.ui_state.undo_stack = prev_undo;
    p.ui_state.redo_stack = prev_redo;
    p.ui_state.layer_material_applied = prev_layer_applied;
    p.ui_state.template_flow_speed = cp.template_flow_speed.clone();
    p.pt_job.engine = cp.engine;
    p.pt_job.spp_override = cp.spp_override;
    p.pt_job.max_bounces = cp.max_bounces;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn architectural_facade_frame_keeps_eye_level_and_gentle_vertical_shift() {
        let (eye, target, shift) = compute_architectural_facade_frame(
            [-10.0, 0.0, -8.0],
            [10.0, 12.0, 8.0],
            "Hero",
            1.65,
            60.0,
        );
        assert!((eye.y - 1.65).abs() < 1e-4);
        assert!(target.y >= eye.y);
        assert!(shift > 0.0 && shift <= 0.25);
        assert!((eye - target).length() > 10.0);
    }

    #[test]
    fn light_aim_direction_points_from_fixture_to_target() {
        let dir = compute_light_direction([2.0, 4.0, 0.0], Some([2.0, 0.0, 0.0]), None);
        assert!((dir[0]).abs() < 1e-5);
        assert!((dir[1] + 1.0).abs() < 1e-5);
        assert!((dir[2]).abs() < 1e-5);
    }

    #[test]
    fn queued_capture_hides_and_restores_overlays_cleanly() {
        let mut ai = AiDirectorState::new();
        ai.hide_overlays_for_capture = true;
        ai.queued_capture = Some((
            2,
            CapturePurpose::ManualAfterSnapshot,
        ));
        assert!(ai.hide_overlays_for_capture);
        if let Some((f, p)) = ai.queued_capture.take() {
            assert_eq!(f, 2);
            ai.queued_capture = Some((f - 1, p));
        }
        assert_eq!(ai.queued_capture.as_ref().map(|x| x.0), Some(1));
        ai.hide_overlays_for_capture = false;
        assert!(!ai.hide_overlays_for_capture);
    }

    #[test]
    fn scene_intel_classifies_interior_vs_exterior_and_light_anchors() {
        let interior = compute_scene_context_intel(
            [-4.0, 0.0, -3.0],
            [4.0, 3.0, 3.0],
            [0.0, 1.5, 2.2],
            [0.0, 1.0, -1.0],
        );
        assert_eq!(interior["scene_space_type"], "interior");
        assert_eq!(interior["camera_inside_bounds"], true);
        let ceiling = interior["suggested_light_anchors"]["ceiling_center"]
            .as_array()
            .unwrap();
        let ceil_y = ceiling[1].as_f64().unwrap();
        assert!(ceil_y > 2.4 && ceil_y <= 3.0);

        let exterior = compute_scene_context_intel(
            [-6.0, 0.0, -6.0],
            [6.0, 8.0, 6.0],
            [18.0, 2.5, 16.0],
            [0.0, 3.0, 0.0],
        );
        assert_eq!(exterior["scene_space_type"], "exterior");
        assert_eq!(exterior["camera_inside_bounds"], false);
    }

    #[test]
    fn placement_zone_and_diagnostics_identify_dark_interior() {
        assert_eq!(classify_placement_zone(0.0, 0.05, 0.0, 3.0), "floor_level");
        assert_eq!(classify_placement_zone(0.7, 0.9, 0.0, 3.0), "lower_furniture_or_counter");
        assert_eq!(classify_placement_zone(2.8, 3.0, 0.0, 3.0), "ceiling_or_roof");
        assert_eq!(classify_placement_zone(0.0, 3.0, 0.0, 3.0), "full_height_structure");
        assert_eq!(rgb_to_hex([1.0, 0.5, 0.0]), "#ff8000");

        let tel = PhotometricTelemetry {
            width: 640,
            height: 360,
            p5_luma: 0.02,
            p50_luma: 0.14,
            p95_luma: 0.45,
            mean_luma: 0.16,
            clipped_pct: 0.5,
            crushed_pct: 34.0,
            warm_cool_bias: -0.09,
            dynamic_range_stops: 4.5,
        };
        let diags = build_scene_diagnostics(
            Some(&tel),
            "interior",
            0,
            &["M04".to_string()],
            5,
            8.0,
            false,
            false,
        );
        assert!(diags.iter().any(|d| d.contains("underexposed")));
        assert!(diags.iter().any(|d| d.contains("interior room with 0 artificial lights")));
        assert!(diags.iter().any(|d| d.contains("M04")));
        assert!(diags.iter().any(|d| d.contains("TwoPoint")));

        let locked_diags = build_scene_diagnostics(
            Some(&tel),
            "interior",
            0,
            &[],
            0,
            8.0,
            false,
            true,
        );
        assert!(!locked_diags.iter().any(|d| d.contains("TwoPoint")));
    }

    #[test]
    fn camera_lock_snapshot_restores_orbit_and_lens_exactly() {
        let mut orbit = OrbitState {
            target: Vec3::new(1.5, 2.0, -3.0),
            yaw: 0.45,
            pitch: -0.2,
            distance: 8.5,
            home: (Vec3::new(1.5, 2.0, -3.0), 0.45, -0.2, 8.5),
            drag_started_in_viewport: false,
        };
        let mut ui = UiState::default();
        ui.fov_h_deg = 52.0;
        ui.focal_mm = 37.0;
        ui.display_mode = DisplayMode::TwoPoint;
        ui.vertical_shift = 0.12;

        let snap = CameraLockSnapshot::capture(&orbit, &ui);
        orbit.target = Vec3::new(99.0, 99.0, 99.0);
        orbit.yaw = 2.0;
        orbit.pitch = 0.9;
        orbit.distance = 30.0;
        ui.fov_h_deg = 90.0;
        ui.focal_mm = 18.0;
        ui.display_mode = DisplayMode::Perspective;
        ui.vertical_shift = -0.3;

        snap.restore(&mut orbit, &mut ui);
        assert_eq!(orbit.target, Vec3::new(1.5, 2.0, -3.0));
        assert!((orbit.yaw - 0.45).abs() < 1e-6);
        assert!((orbit.pitch - (-0.2)).abs() < 1e-6);
        assert!((orbit.distance - 8.5).abs() < 1e-6);
        assert!((ui.fov_h_deg - 52.0).abs() < 1e-6);
        assert_eq!(ui.display_mode, DisplayMode::TwoPoint);
        assert!((ui.vertical_shift - 0.12).abs() < 1e-6);
    }

    #[test]
    fn clamp_point_in_frustum_keeps_inside_and_clamps_behind_or_wide() {
        let eye = Vec3::ZERO;
        let forward = Vec3::NEG_Z;
        let right = Vec3::X;
        let up = Vec3::Y;

        let (inside, ch_in) = clamp_point_in_frustum(
            Vec3::new(0.5, 0.2, -5.0),
            eye,
            forward,
            right,
            up,
            0.7,
            0.4,
            0.5,
            40.0,
        );
        assert!(!ch_in);
        assert!((inside - Vec3::new(0.5, 0.2, -5.0)).length() < 1e-5);

        let (behind, ch_behind) = clamp_point_in_frustum(
            Vec3::new(10.0, 10.0, 4.0),
            eye,
            forward,
            right,
            up,
            0.7,
            0.4,
            0.6,
            40.0,
        );
        assert!(ch_behind);
        assert!((behind - eye).dot(forward) >= 0.59);
        assert!(behind.x.abs() <= 0.6 * 0.7 * 0.90 + 1e-4);
    }

    #[test]
    fn scene_op_and_ies_normalization_work_cleanly() {
        assert_eq!(normalize_ies_profile_name("downlight_wide"), "preset:wide_flood_80");
        assert_eq!(normalize_ies_profile_name("wall_washer"), "preset:wall_washer");

        let mut ui = UiState::default();
        let orbit = OrbitState {
            target: Vec3::new(1.0, 2.0, 3.0),
            yaw: 0.2,
            pitch: -0.1,
            distance: 5.0,
            home: (Vec3::new(1.0, 2.0, 3.0), 0.2, -0.1, 5.0),
            drag_started_in_viewport: false,
        };
        let op = SceneOp {
            hide_layers: Some(vec!["Roof".into()]),
            show_layers: None,
            hide_objects: Some(vec!["TempBox".into()]),
            show_objects: None,
            lock_objects: Some(vec!["Floor".into()]),
            unlock_objects: None,
            display_mode: Some("TwoPoint".into()),
            composition_grid: Some("RuleOfThirds".into()),
            show_light_source: Some(false),
            render_frame_visible: Some(true),
            add_tour_waypoint: Some("Shot 1".into()),
            clear_tour: None,
            camera_move_template: None,
        };
        let res = apply_scene_op_inner(true, &mut ui, &orbit, &op);
        assert!(ui.hidden_layers.iter().any(|x| x == "Roof"));
        assert!(ui.hidden_objects.contains("TempBox"));
        assert!(ui.locked_objects.contains("Floor"));
        assert_eq!(ui.display_mode, DisplayMode::Perspective); // camera lock keeps display_mode unchanged
        assert_eq!(ui.comp_grid, CompositionGrid::RuleOfThirds);
        assert!(!ui.show_light_source);
        assert!(ui.render_frame_visible);
        assert_eq!(ui.tour_waypoints.len(), 1);
        assert!(res["note"].as_str().unwrap().contains("locked"));
    }
}
