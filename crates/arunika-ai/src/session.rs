//! Bounded Observe -> Critique -> Edit -> Verify worker loop for the AI Render Director.

use crate::protocol::{
    call_model_turn_with_options, is_retryable_free_fallback_error, ChatRole, ChatTurn,
    ImageAttachment, TokenUsage, TurnOptions,
};
use crate::providers::{is_free_model_id, ProviderConfig, ProviderId, ToolCallingMode};
use crate::tools::{all_tool_definitions, parse_tool_call, AiToolCall};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

pub const ARUNIKA_INTRO_BRIEF: &str = "\
[Arunika Render Overview]
Arunika Render is a standalone real-time PBR + Studio Path Tracer architectural renderer paired with SketchUp Live Sync (right-handed Y-up meters, +Y up, physical lumens lighting, Kelvin color temperature, AgX/ACES/Reinhard tonemapping).
Adjustable capabilities & exact tool mapping:
- Inspect scene & visuals: `get_scene_summary`, `capture_preview`, `capture_material_swatches` (numbered tile contact sheet M01, M02...)
- Sun, Sky & Environment: `set_environment` (`time_of_day_preset`, `sky_mode`, `sun_elevation_deg`, `sun_azimuth_deg`, `sun_intensity`, `sun_kelvin`, `exposure_ev`, `auto_exposure`, `auto_exposure_max_boost`, `shadow_brightness`, `shadow_quality`, `soft_shadows`, `view_preset`, `caustics`, `bounce_gi`, `env_intensity`, `fog_on`, `fog_density`, `cloud_on`, `cloud_kind`, `cloud_amount`, `mid_clouds`, `cirrus`, `ground_kind`, `ground_brightness`, `section_cut_enabled`, `section_axis`, `section_offset`, `section_flip`, `hdri_path`)
- PBR Materials & Textures: `batch_update_materials` (`material_name`, `template_preset`, `library_material`, `albedo`, `roughness`, `metallic`, `ior`, `transmission`, `thickness`, `attenuation_color`, `attenuation_distance`, `subsurface`, `clearcoat`, `anisotropy_strength`, `anisotropy_rotation_deg`, `specular`, `specular_tint`, `normal_strength`, `ao_strength`, `parallax_scale`, `auto_maps`, `emissive`, `emissive_intensity`, `emissive_color`, `emissive_light_only`, `emissive_cast_shadow`, `emissive_range`, `cast_shadow`, `unlit`, `triplanar_uv`, `edge_bevel_mm`, `double_sided`, `uv_scale`, `uv_stretch`, `uv_offset`, `uv_rotate_deg`, `uv_flip_h`, `uv_flip_v`, `reset_uv`, `normal_on`, `rough_on`, `metal_on`, `ao_on`, `depth_on`, `clear_maps`, `assign_to_layer`, `detach_from_layer`)
- Light Objects: `manage_lights` (`action`=add|update|delete|clear_non_synced, `kind`=Point|Spot|Rect|Strip|Disc, `name`, `screen_uv`=[u,v], `surface_offset_m`, `position`=[x,y,z], `aim_at`=[x,y,z], `direction`, `right_axis`, `group`, `link_shared_defs`, `intensity_lumens`, `temperature_kelvin`, `color`, `range`, `size`, `inner_angle_deg`, `outer_angle_deg`, `cast_shadow`, `fixture_visible`, `light_only`, `on`, `ies_profile`)
- Post-FX & Workspace: `set_post_fx` (`tonemapping`, `bloom_intensity`, `grade_enabled`, `grade_saturation`, `grade_contrast`, `sharpen_enabled`, `sharpen_amount`, `vignette_enabled`, `grain_enabled`, `ca_enabled`, `distortion_enabled`, `ssao_enabled`, `ssao_radius`, `ssao_quality`, `dof_enabled`, `dof_bokeh`), `set_camera` (DoF only while camera locked), `manage_views`, `manage_scene` (layer/object visibility & locks, `display_mode`, `composition_grid`, `show_light_source`), `configure_and_render`.";

pub const ARCHITECTURAL_SYSTEM_PROMPT: &str = "\
You are Arunika AI Render Director — an architectural look-development, lighting, PBR material, and mood director operating INSIDE Arunika Render.
Your job is to transform the user's CURRENT VIEWPORT SHOT into a photorealistic render using Arunika's deterministic physical parameters — NEVER move or change the user's camera pose/framing unless explicitly unlocked, and NEVER alter geometry or hallucinate objects outside what is visible in the viewport.

Workflow rules:
1. Viewport-First Scope & Camera Lock: Work STRICTLY inside the currently framed viewport. Do NOT call `set_camera` to move `eye`, `target`, `fov`, or `display_mode`, and do NOT call `manage_views(select_view)`. Keep the user's exact camera untouched.
2. Spatial Coordinate System & Light Placement: Arunika uses right-handed Y-up meters (`+Y` up). The Scene Brief includes `coordinate_system` (camera `eye_m`, `target_m`, basis `forward`, `right`, `up`), `viewport_bounds` (`visible_bounds_min_m`, `visible_bounds_max_m`, `visible_floor_y_m`, `visible_ceiling_y_m`), and `viewport_surface_anchors` (raycasted visible ceiling/wall/floor/ground points with `screen_uv` `[u,v]`, `world_pos_m` `[x,y,z]`, `normal`, and `role`).
   - Prefer `screen_uv: [u, v]` (0,0 top-left to 1,1 bottom-right of viewport) OR coordinates from `viewport_surface_anchors` when placing lights so every light lands on an actual visible surface inside the current shot!
   - Aim lights cleanly using `aim_at: [x, y, z]` (pointing from light `position` toward a visible floor/wall/furniture anchor) or `direction`.
3. Correlate Materials & Diagnostics: Start making concrete look-dev edits (`set_environment`, `batch_update_materials`, `manage_lights`, `set_post_fx`, `manage_scene`) on Turn 1 using the Scene Brief (`M01..` ranked by visible screen coverage). Protect crisp signage/logos (never set `auto_maps: true` on `likely_signage_or_graphic`).
4. Interior vs. Exterior Lighting: For `interior`, place `Spot`/`Disc`/`Rect`/`Strip` lights on visible ceiling/wall anchors inside `viewport_bounds` (downlights 900-2500 lm, linear strips 2000-5000 lm, warm accent 2700-3500K, `bounce_gi` 1.1-1.5). For `exterior`, refine sun azimuth/elevation/kelvin, GeoSky clouds, ground material, shadows, and gentle facade accents within the visible frame.
5. Verify before finishing: after applying edits, call `capture_preview` to visually verify the final viewport (never moving the camera), then summarize what changed.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogKind {
    Info,
    Assistant,
    ToolCall,
    ToolResult,
    Warning,
}

/// Messages sent from the background AI worker thread to the Bevy viewer.
#[derive(Debug)]
pub enum WorkerToApp {
    Status(String),
    Iteration(u8, u8),
    Log { kind: LogKind, message: String },
    ExecuteTool { call_id: String, call: AiToolCall },
    Finished { summary: String, usage: TokenUsage },
    Failed(String),
}

/// Responses sent from the Bevy viewer back to the background AI worker thread.
#[derive(Debug)]
pub enum AppToWorker {
    ToolResult {
        call_id: String,
        json_result: Value,
        images: Vec<ImageAttachment>,
    },
}

fn is_mutating_tool(call: &AiToolCall) -> bool {
    !matches!(
        call,
        AiToolCall::GetSceneSummary
            | AiToolCall::CapturePreview { .. }
            | AiToolCall::CaptureMaterialSwatches { .. }
    )
}

/// Optional runtime capability & free-model fallback hints passed from the viewer UI.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    pub model_supports_native_tools: bool,
    pub model_supports_vision: Option<bool>,
    /// Ordered backup models as `(model_id, supports_vision, supports_native_tools)`.
    pub fallback_free_models: Vec<(String, bool, bool)>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            model_supports_native_tools: true,
            model_supports_vision: None,
            fallback_free_models: Vec::new(),
        }
    }
}

/// Execute the bounded AI Render Director agent loop on the calling thread.
pub fn run_director_session(
    cfg: ProviderConfig,
    secret: Option<String>,
    user_goal: String,
    initial_preview: Option<(ImageAttachment, Value)>,
    tx: &Sender<WorkerToApp>,
    rx: &Receiver<AppToWorker>,
    cancel: &Arc<AtomicBool>,
) {
    run_director_session_with_options(
        cfg,
        secret,
        user_goal,
        initial_preview,
        SessionOptions::default(),
        tx,
        rx,
        cancel,
    );
}

/// Execute the bounded AI Render Director agent loop with explicit native-tool capability info.
pub fn run_director_session_with_mode(
    cfg: ProviderConfig,
    secret: Option<String>,
    user_goal: String,
    initial_preview: Option<(ImageAttachment, Value)>,
    model_supports_native_tools: bool,
    tx: &Sender<WorkerToApp>,
    rx: &Receiver<AppToWorker>,
    cancel: &Arc<AtomicBool>,
) {
    run_director_session_with_options(
        cfg,
        secret,
        user_goal,
        initial_preview,
        SessionOptions {
            model_supports_native_tools,
            ..SessionOptions::default()
        },
        tx,
        rx,
        cancel,
    );
}

/// Execute the bounded AI Render Director agent loop with Budget/Free-tier & fallback options.
pub fn run_director_session_with_options(
    cfg: ProviderConfig,
    secret: Option<String>,
    user_goal: String,
    initial_preview: Option<(ImageAttachment, Value)>,
    opts: SessionOptions,
    tx: &Sender<WorkerToApp>,
    rx: &Receiver<AppToWorker>,
    cancel: &Arc<AtomicBool>,
) {
    let mut active_cfg = cfg;
    let max_iters = active_cfg.max_iterations.clamp(1, 8);
    let tools = all_tool_definitions();
    let mut total_usage = TokenUsage::default();

    let is_free_active = active_cfg.budget_mode
        || is_free_model_id(
            active_cfg.provider,
            active_cfg.active_model(),
            &active_cfg.custom_endpoint,
        );

    let mut initial_text = format!("User rendering goal:\n{}", user_goal.trim());
    let mut initial_images = Vec::new();
    if let Some((img, telemetry_json)) = initial_preview {
        initial_text.push_str(&format!(
            "\n\nInitial viewport telemetry & Scene Brief:\n{}",
            telemetry_json
        ));
        initial_images.push(img);
    }

    let mut turns = vec![ChatTurn {
        role: ChatRole::User,
        text: initial_text,
        images: initial_images,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
    }];

    let mut system_prompt = format!("{ARUNIKA_INTRO_BRIEF}\n\n{ARCHITECTURAL_SYSTEM_PROMPT}");
    if is_free_active {
        system_prompt.push_str(
            "\n\n[Budget / Free-Tier Mode]\n\
            Stay compact and quota-friendly: combine all environment, PBR material, light, post-FX, and camera adjustments into ONE `actions` batch on Turn 1 using the Pre-Loaded Scene Brief (`M01`..`M16`). Do NOT spend extra calls on `get_scene_summary` or `capture_material_swatches` unless required; 1-2 API turns total is ideal.",
        );
    }

    let mut force_prompt_tools = match active_cfg.tool_mode {
        ToolCallingMode::JsonActionsOnly => true,
        ToolCallingMode::NativeToolsOnly => false,
        ToolCallingMode::Auto => {
            !opts.model_supports_native_tools
                || (is_free_active && active_cfg.provider != ProviderId::GoogleGemini)
        }
    };
    let mut active_vision_override = opts.model_supports_vision;
    let mut fallback_queue: Vec<(String, bool, bool)> = opts
        .fallback_free_models
        .into_iter()
        .filter(|(id, _, _)| id != active_cfg.active_model())
        .collect();
    let mut rotations_used: u8 = 0;

    let mode_label = if force_prompt_tools {
        "Universal JSON Actions"
    } else {
        "Native Tools"
    };
    let budget_tag = if is_free_active { " · Budget/Free" } else { "" };
    let _ = tx.send(WorkerToApp::Status(format!(
        "Contacting {} ({} · {mode_label}{budget_tag})...",
        active_cfg.provider.spec().short_badge,
        active_cfg.active_model()
    )));
    if force_prompt_tools {
        let _ = tx.send(WorkerToApp::Log {
            kind: LogKind::Info,
            message: format!(
                "Using Universal JSON Actions mode for {} (works with regular & free vision models).",
                active_cfg.active_model()
            ),
        });
    }

    let is_loopback_ep = active_cfg
        .resolve_endpoint_url()
        .map(|ep| {
            ep.contains("127.0.0.1") || ep.contains("localhost") || ep.contains("[::1]")
        })
        .unwrap_or(false);

    let mut force_text_only = false;
    let mut edits_applied: usize = 0;
    let mut nudged_for_actions = false;
    let mut iter: u8 = 1;
    let max_turns = max_iters.saturating_add(1);

    while iter <= max_iters || nudged_for_actions {
        if iter > max_turns {
            break;
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = tx.send(WorkerToApp::Failed("AI Director run cancelled by user.".to_string()));
            return;
        }
        if iter > 1 && is_free_active && !is_loopback_ep {
            // Respect free-tier RPM limits between iterations while keeping cancellation responsive.
            for _ in 0..15 {
                if cancel.load(Ordering::Relaxed) {
                    let _ = tx.send(WorkerToApp::Failed(
                        "AI Director run cancelled by user.".to_string(),
                    ));
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
        let display_step = iter.min(max_iters);
        let _ = tx.send(WorkerToApp::Iteration(display_step, max_iters));
        let _ = tx.send(WorkerToApp::Status(format!(
            "Thinking (step {display_step}/{max_iters} · {})...",
            active_cfg.active_model()
        )));

        let resp = match call_model_turn_with_options(
            &active_cfg,
            secret.as_deref(),
            &system_prompt,
            &turns,
            &tools,
            TurnOptions {
                max_tokens: active_cfg.max_tokens.clamp(256, 8192),
                force_prompt_tools,
                force_text_only,
                vision_override: active_vision_override,
                rate_limit_retries: if is_free_active { 2 } else { 1 },
            },
        ) {
            Ok(r) => r,
            Err(e) => {
                if is_free_active
                    && is_retryable_free_fallback_error(&e)
                    && rotations_used < 3
                    && !fallback_queue.is_empty()
                {
                    let (next_id, next_vision, next_tools) = fallback_queue.remove(0);
                    rotations_used = rotations_used.saturating_add(1);
                    let prev_id = active_cfg.active_model().to_string();
                    active_cfg.model = next_id.clone();
                    active_vision_override = Some(next_vision);
                    if active_cfg.tool_mode == ToolCallingMode::Auto {
                        force_prompt_tools =
                            !next_tools || active_cfg.provider != ProviderId::GoogleGemini;
                    }
                    let _ = tx.send(WorkerToApp::Log {
                        kind: LogKind::Warning,
                        message: format!(
                            "Free-tier congestion on '{prev_id}' ({e}) — auto-switching to backup free model '{next_id}'..."
                        ),
                    });
                    continue;
                }
                let _ = tx.send(WorkerToApp::Failed(e));
                return;
            }
        };
        if resp.used_prompt_tools && !force_prompt_tools {
            force_prompt_tools = true;
            let _ = tx.send(WorkerToApp::Log {
                kind: LogKind::Info,
                message: "Switched to Universal JSON Actions compatibility mode for this model.".to_string(),
            });
        }
        if resp.used_text_only_fallback && !force_text_only {
            force_text_only = true;
            let _ = tx.send(WorkerToApp::Log {
                kind: LogKind::Info,
                message: "Switched to text/telemetry-only compatibility mode for this endpoint.".to_string(),
            });
        }

        total_usage.add(resp.usage);

        if !resp.assistant_text.trim().is_empty() {
            let _ = tx.send(WorkerToApp::Log {
                kind: LogKind::Assistant,
                message: resp.assistant_text.trim().to_string(),
            });
        }

        if resp.tool_calls.is_empty() {
            if resp.finish_reason.as_deref() == Some("length")
                && resp.assistant_text.trim().is_empty()
            {
                let _ = tx.send(WorkerToApp::Failed(format!(
                    "{} hit Max Tokens before outputting actions (thinking/reasoning tokens filled the budget). Increase Max Tokens (e.g. 2048-4096) or switch Control Mode to JSON Actions.",
                    active_cfg.active_model()
                )));
                return;
            }

            if edits_applied == 0
                && !nudged_for_actions
                && active_cfg.tool_mode != ToolCallingMode::NativeToolsOnly
            {
                nudged_for_actions = true;
                force_prompt_tools = true;
                let _ = tx.send(WorkerToApp::Log {
                    kind: LogKind::Warning,
                    message: "Model replied with text instead of edits — switching to Universal JSON Actions and requesting concrete scene adjustments...".to_string(),
                });
                if !resp.assistant_text.trim().is_empty() {
                    turns.push(ChatTurn {
                        role: ChatRole::Assistant,
                        text: resp.assistant_text.clone(),
                        images: Vec::new(),
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_name: None,
                    });
                }
                turns.push(ChatTurn {
                    role: ChatRole::User,
                    text: "You have NOT changed anything in the Arunika scene yet (0 edits applied). Do NOT describe edits in prose — respond RIGHT NOW with ONLY a JSON `{\"actions\": [...]}` object using `set_environment`, `batch_update_materials`, `manage_lights`, `set_post_fx`, or `set_camera` referencing the M01/M02 materials and lights in the Scene Brief.".to_string(),
                    images: Vec::new(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                });
                iter = iter.saturating_add(1);
                continue;
            }

            if edits_applied == 0 {
                let preview: String = resp.assistant_text.trim().chars().take(160).collect();
                let hint = if preview.is_empty() {
                    "empty response".to_string()
                } else {
                    format!("model replied: \"{preview}\"")
                };
                let _ = tx.send(WorkerToApp::Failed(format!(
                    "No scene edits were applied by {} ({hint}). Try Control Mode: JSON Actions, increase Max Tokens (>= 2048), or switch to a Vision+Tools model.",
                    active_cfg.active_model()
                )));
                return;
            }

            let summary = if resp.assistant_text.trim().is_empty() {
                format!("AI Director applied {edits_applied} edit batch(es).")
            } else {
                resp.assistant_text.trim().to_string()
            };
            let _ = tx.send(WorkerToApp::Finished {
                summary,
                usage: total_usage,
            });
            return;
        }
        // Reset bonus-nudge continuation flag once the model emits actions cleanly.
        nudged_for_actions = false;

        turns.push(ChatTurn {
            role: ChatRole::Assistant,
            text: resp.assistant_text.clone(),
            images: Vec::new(),
            tool_calls: resp.tool_calls.clone(),
            tool_call_id: None,
            tool_name: None,
        });

        for tc in resp.tool_calls {
            if cancel.load(Ordering::Relaxed) {
                let _ = tx.send(WorkerToApp::Failed("AI Director run cancelled by user.".to_string()));
                return;
            }

            let parsed = match parse_tool_call(&tc.name, &tc.arguments) {
                Ok(call) => call,
                Err(parse_err) => {
                    let _ = tx.send(WorkerToApp::Log {
                        kind: LogKind::Warning,
                        message: format!("Rejected invalid tool call '{}': {parse_err}", tc.name),
                    });
                    turns.push(ChatTurn {
                        role: ChatRole::Tool,
                        text: json!({ "error": parse_err }).to_string(),
                        images: Vec::new(),
                        tool_calls: Vec::new(),
                        tool_call_id: Some(tc.id),
                        tool_name: Some(tc.name),
                    });
                    continue;
                }
            };
            let mutates = is_mutating_tool(&parsed);

            let _ = tx.send(WorkerToApp::Status(format!("Executing {}...", tc.name)));
            let _ = tx.send(WorkerToApp::Log {
                kind: LogKind::ToolCall,
                message: format!("{} {}", tc.name, tc.arguments),
            });
            let _ = tx.send(WorkerToApp::ExecuteTool {
                call_id: tc.id.clone(),
                call: parsed,
            });

            // Wait for main ECS world to execute the tool call and return telemetry + optional preview image.
            let app_reply = loop {
                if cancel.load(Ordering::Relaxed) {
                    let _ = tx.send(WorkerToApp::Failed("AI Director run cancelled by user.".to_string()));
                    return;
                }
                match rx.recv_timeout(std::time::Duration::from_millis(120)) {
                    Ok(AppToWorker::ToolResult {
                        call_id,
                        json_result,
                        images,
                    }) if call_id == tc.id => {
                        break (json_result, images);
                    }
                    Ok(_) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        let _ = tx.send(WorkerToApp::Failed(
                            "Viewer disconnected before AI Director tool finished.".to_string(),
                        ));
                        return;
                    }
                }
            };

            if mutates && app_reply.0.get("error").is_none() {
                edits_applied += 1;
            }

            let summary_txt = serde_json::to_string(&app_reply.0).unwrap_or_else(|_| "{}".to_string());
            let _ = tx.send(WorkerToApp::Log {
                kind: LogKind::ToolResult,
                message: format!("{} -> {}", tc.name, summary_txt.chars().take(180).collect::<String>()),
            });
            turns.push(ChatTurn {
                role: ChatRole::Tool,
                text: summary_txt,
                images: app_reply.1,
                tool_calls: Vec::new(),
                tool_call_id: Some(tc.id),
                tool_name: Some(tc.name),
            });
        }
        iter = iter.saturating_add(1);
    }

    if edits_applied == 0 {
        let _ = tx.send(WorkerToApp::Failed(format!(
            "Reached {max_iters} step limit without applying any scene edits from {}. Try JSON Actions mode or a higher Max Tokens value.",
            active_cfg.active_model()
        )));
    } else {
        let _ = tx.send(WorkerToApp::Finished {
            summary: format!(
                "Applied {edits_applied} edit batch(es) across {max_iters} steps. Review the scene or run another refinement prompt."
            ),
            usage: total_usage,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ProviderId;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn bounded_session_executes_tool_calls_and_respects_max_iterations() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        // Serve 2 turns: turn 1 requests get_scene_summary, turn 2 completes with final text.
        std::thread::spawn(move || {
            for turn_idx in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(hdr_end) = text.find("\r\n\r\n") {
                                let cl = text[..hdr_end]
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= hdr_end + 4 + cl {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let body = if turn_idx == 0 {
                    r#"{"choices":[{"message":{"role":"assistant","content":"Adjusting exposure.","tool_calls":[{"id":"c1","type":"function","function":{"name":"set_environment","arguments":"{\"exposure_ev\":0.25}"}}]}}],"usage":{"prompt_tokens":40,"completion_tokens":15}}"#
                } else {
                    r#"{"choices":[{"message":{"role":"assistant","content":"Scene calibrated cleanly."}}],"usage":{"prompt_tokens":60,"completion_tokens":10}}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenAi);
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        cfg.max_iterations = 4;

        let (w_tx, w_rx) = std::sync::mpsc::channel();
        let (a_tx, a_rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));

        let c2 = cancel.clone();
        std::thread::spawn(move || {
            run_director_session(
                cfg,
                Some("sk-test".to_string()),
                "Balance lighting".to_string(),
                None,
                &w_tx,
                &a_rx,
                &c2,
            );
        });

        let mut finished_ok = false;
        while let Ok(msg) = w_rx.recv_timeout(std::time::Duration::from_secs(5)) {
            match msg {
                WorkerToApp::ExecuteTool { call_id, call } => {
                    assert_eq!(call.name(), "set_environment");
                    let _ = a_tx.send(AppToWorker::ToolResult {
                        call_id,
                        json_result: json!({"ok": true}),
                        images: Vec::new(),
                    });
                }
                WorkerToApp::Finished { summary, usage } => {
                    assert!(summary.contains("Scene calibrated cleanly"));
                    assert_eq!(usage.input_tokens, 100);
                    finished_ok = true;
                    break;
                }
                WorkerToApp::Failed(e) => panic!("Unexpected session failure: {e}"),
                _ => {}
            }
        }
        assert!(finished_ok);
    }

    #[test]
    fn zero_edit_prose_triggers_json_action_nudge_and_applies_edit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        // Turn 1: prose only (0 edits) -> Turn 2 (auto-nudge JSON mode): actions JSON -> Turn 3: final summary.
        std::thread::spawn(move || {
            for turn_idx in 0..3 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(hdr_end) = text.find("\r\n\r\n") {
                                let cl = text[..hdr_end]
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= hdr_end + 4 + cl {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let body = match turn_idx {
                    0 => r#"{"choices":[{"message":{"role":"assistant","content":"I recommend brightening exposure slightly."}}],"usage":{"prompt_tokens":30,"completion_tokens":10}}"#,
                    1 => r#"{"choices":[{"message":{"role":"assistant","content":"{\"actions\":[{\"tool\":\"set_environment\",\"args\":{\"exposure_ev\":0.4}}]}"}}],"usage":{"prompt_tokens":50,"completion_tokens":20}}"#,
                    _ => r#"{"choices":[{"message":{"role":"assistant","content":"Brightened exposure."}}],"usage":{"prompt_tokens":60,"completion_tokens":10}}"#,
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenAi);
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        cfg.max_iterations = 4;

        let (w_tx, w_rx) = std::sync::mpsc::channel();
        let (a_tx, a_rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::spawn(move || {
            run_director_session_with_mode(
                cfg,
                Some("sk-test".to_string()),
                "Brighten kitchen".to_string(),
                None,
                true,
                &w_tx,
                &a_rx,
                &c2,
            );
        });

        let mut saw_nudge_warn = false;
        let mut applied_env = false;
        let mut finished_ok = false;
        while let Ok(msg) = w_rx.recv_timeout(std::time::Duration::from_secs(5)) {
            match msg {
                WorkerToApp::Log { kind: LogKind::Warning, message }
                    if message.contains("Universal JSON Actions") =>
                {
                    saw_nudge_warn = true;
                }
                WorkerToApp::ExecuteTool { call_id, call } => {
                    assert_eq!(call.name(), "set_environment");
                    applied_env = true;
                    let _ = a_tx.send(AppToWorker::ToolResult {
                        call_id,
                        json_result: json!({"ok": true}),
                        images: Vec::new(),
                    });
                }
                WorkerToApp::Finished { summary, .. } => {
                    assert!(summary.contains("Brightened exposure"));
                    finished_ok = true;
                    break;
                }
                WorkerToApp::Failed(e) => panic!("Unexpected session failure: {e}"),
                _ => {}
            }
        }
        assert!(saw_nudge_warn && applied_env && finished_ok);
    }

    #[test]
    fn budget_mode_rotates_to_fallback_free_model_on_429_and_applies_edits() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        // Attempts 0..3 fail 429 on congested primary free model -> rotates to backup free model -> edits & completes.
        let req_handle = std::thread::spawn(move || {
            let mut models_seen = Vec::new();
            for idx in 0..5 {
                let (mut s, _) = listener.accept().unwrap();
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&tmp[..n]);
                            let text = String::from_utf8_lossy(&buf);
                            if let Some(hdr_end) = text.find("\r\n\r\n") {
                                let cl = text[..hdr_end]
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= hdr_end + 4 + cl {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let raw_req = String::from_utf8_lossy(&buf);
                let json_body = raw_req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                if let Ok(v) = serde_json::from_str::<Value>(json_body) {
                    if let Some(m) = v.get("model").and_then(|x| x.as_str()) {
                        models_seen.push(m.to_string());
                    }
                }
                let resp = if idx < 3 {
                    let body = r#"{"error":{"message":"Upstream rate limit exceeded"}}"#;
                    format!(
                        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else if idx == 3 {
                    let body = r#"{"choices":[{"message":{"role":"assistant","content":"{\"actions\":[{\"tool\":\"set_environment\",\"args\":{\"exposure_ev\":0.5}}]}"}}],"usage":{"prompt_tokens":20,"completion_tokens":15}}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    let body = r#"{"choices":[{"message":{"role":"assistant","content":"Applied balanced exposure on free backup."}}],"usage":{"prompt_tokens":30,"completion_tokens":10}}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                };
                let _ = s.write_all(resp.as_bytes());
            }
            models_seen
        });

        let mut cfg = ProviderConfig::default();
        cfg.set_provider(ProviderId::OpenRouter);
        cfg.model = "primary/congested:free".to_string();
        cfg.budget_mode = true;
        cfg.custom_endpoint = format!("http://127.0.0.1:{port}/v1/chat/completions");
        cfg.max_iterations = 2;

        let (w_tx, w_rx) = std::sync::mpsc::channel();
        let (a_tx, a_rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::spawn(move || {
            run_director_session_with_options(
                cfg,
                Some("sk-or-test".to_string()),
                "Brighten kitchen".to_string(),
                None,
                SessionOptions {
                    model_supports_native_tools: false,
                    model_supports_vision: Some(true),
                    fallback_free_models: vec![("good/fallback:free".to_string(), true, false)],
                },
                &w_tx,
                &a_rx,
                &c2,
            );
        });

        let mut saw_rotation = false;
        let mut applied_env = false;
        let mut finished_ok = false;
        while let Ok(msg) = w_rx.recv_timeout(std::time::Duration::from_secs(5)) {
            match msg {
                WorkerToApp::Log { kind: LogKind::Warning, message }
                    if message.contains("auto-switching") && message.contains("good/fallback:free") =>
                {
                    saw_rotation = true;
                }
                WorkerToApp::ExecuteTool { call_id, call } => {
                    assert_eq!(call.name(), "set_environment");
                    applied_env = true;
                    let _ = a_tx.send(AppToWorker::ToolResult {
                        call_id,
                        json_result: json!({"ok": true}),
                        images: Vec::new(),
                    });
                }
                WorkerToApp::Finished { summary, .. } => {
                    assert!(summary.contains("Applied balanced exposure"));
                    finished_ok = true;
                    break;
                }
                WorkerToApp::Failed(e) => panic!("Unexpected session failure: {e}"),
                _ => {}
            }
        }
        let models_seen = req_handle.join().unwrap();
        assert!(saw_rotation && applied_env && finished_ok);
        assert!(models_seen.iter().any(|m| m == "primary/congested:free"));
        assert!(models_seen.iter().any(|m| m == "good/fallback:free"));
    }

    #[test]
    fn arunika_intro_brief_covers_core_adjustable_systems() {
        for needle in [
            "Arunika Render",
            "set_environment",
            "manage_lights",
            "batch_update_materials",
            "set_camera",
            "set_post_fx",
            "configure_and_render",
        ] {
            assert!(
                ARUNIKA_INTRO_BRIEF.contains(needle),
                "intro brief must mention {needle}"
            );
        }
    }
}
